"""
SSH Offload & Load-Balance Runner for Sandrune SPIR-V Verifier & CEGIS.

Safety & load-balance policy:
  1. Block hosts listed in `SANDRUNE_VERIFY_BANNED_HOSTS` (`validate_remote_host`).
  2. Cap workers cleanly to `<= 4` (`MAX_WORKERS = 4`) locally and on remote hosts.
  3. Always check `uptime` (`load1 < 14.0`) BEFORE launching remote Z3/CEGIS tasks.
  4. Stream `.py` + `.spv` payloads via `tar` over SSH stdin into `mktemp -d /tmp/sandrune-m2-XXXXXX`
     protected by `trap 'rm -rf "$WORK"' EXIT`, returning JSON cleanly on stdout.
  5. If `--remote` is omitted and `z3` is importable locally, execute cleanly in-process.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .compiler import REPO_ROOT

MAX_WORKERS = 4
MAX_REMOTE_LOAD1 = 14.0
BANNED_HOSTS = frozenset(
    h.strip().lower()
    for h in os.environ.get("SANDRUNE_VERIFY_BANNED_HOSTS", "blocked-host").split(",")
    if h.strip()
)
_UNSAFE_HOST_CHARS = set(";&|`$()<>\\\"' \t\r\n\0")


def cap_workers(workers: int | None) -> int:
    """Clamp requested worker count strictly into [1, MAX_WORKERS]."""
    if workers is None:
        return MAX_WORKERS
    return max(1, min(int(workers), MAX_WORKERS))


def has_local_z3() -> bool:
    """Return True if z3-solver is importable in the current Python environment."""
    return importlib.util.find_spec("z3") is not None


def validate_remote_host(host: str) -> str:
    """
    Validate SSH target hostname against safety & offload policy.
    Explicitly rejects hosts in `SANDRUNE_VERIFY_BANNED_HOSTS` and control/shell metacharacters.
    """
    if not isinstance(host, str):
        raise ValueError("Remote host must be a string")
    cleaned = host.strip()
    if not cleaned:
        raise ValueError("Remote host cannot be empty")
    if any(ord(ch) < 32 or ord(ch) == 127 or ch in _UNSAFE_HOST_CHARS for ch in cleaned):
        raise ValueError(f"Unsafe characters in remote host: {cleaned!r}")

    bare = cleaned.rsplit("@", 1)[-1].split(":", 1)[0].lower()
    if bare in BANNED_HOSTS or any(bare.startswith(b + ".") or bare.endswith("." + b) for b in BANNED_HOSTS):
        raise ValueError(
            f"Refusing to offload to '{cleaned}': host is blocked by SANDRUNE_VERIFY_BANNED_HOSTS policy"
        )
    return cleaned


def parse_uptime_load1(uptime_output: str) -> float:
    """Extract 1-minute load average from `uptime` output."""
    m = re.search(r"load averages?:\s*([0-9]+(?:\.[0-9]+)?)", uptime_output, flags=re.IGNORECASE)
    if not m:
        raise RuntimeError(f"Could not parse load average from uptime output: {uptime_output!r}")
    return float(m.group(1))


def check_remote_uptime(host: str, max_load1: float = MAX_REMOTE_LOAD1) -> float:
    """Run `ssh <host> uptime` and refuse offload if load1 >= max_load1."""
    host = validate_remote_host(host)
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, "uptime"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"SSH uptime check failed on {host} (rc={proc.returncode}): {proc.stderr.strip()}")
    load1 = parse_uptime_load1(proc.stdout)
    if load1 >= max_load1:
        raise RuntimeError(
            f"Remote host {host} is busy (load1={load1:.2f} >= {max_load1:.1f}); refusing offload"
        )
    return load1


def build_remote_tar_bytes(
    mode: str,
    payload: dict[str, Any],
    spv_files: dict[str, bytes] | None = None,
    include_ggml_cpp: bool = False,
    repo_root: Path = REPO_ROOT,
    cpp_path: Path | None = None,
) -> bytes:
    """Package `tools/sandrune/verify_spirv/*.py`, `.spv` payloads, and request JSON into a gzip tar stream."""
    pkg_dir = Path(__file__).resolve().parent
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for py_path in sorted(pkg_dir.rglob("*.py")):
            if "__pycache__" in py_path.parts or py_path.parts[-2] == "tests":
                continue
            rel = Path("tools/sandrune/verify_spirv") / py_path.relative_to(pkg_dir)
            tf.add(str(py_path), arcname=rel.as_posix())

        if include_ggml_cpp:
            resolved_cpp = cpp_path if cpp_path is not None else (repo_root / "ggml" / "src" / "ggml-vulkan" / "ggml-vulkan.cpp")
            if resolved_cpp.exists():
                tf.add(str(resolved_cpp), arcname="ggml/src/ggml-vulkan/ggml-vulkan.cpp")

        if spv_files:
            for name, raw in sorted(spv_files.items()):
                info = tarfile.TarInfo(name=f"spv_bundle/{name}.spv")
                info.size = len(raw)
                tf.addfile(info, io.BytesIO(raw))

        req_bytes = json.dumps({"mode": mode, "payload": payload}).encode("utf-8")
        req_info = tarfile.TarInfo(name="remote_request.json")
        req_info.size = len(req_bytes)
        tf.addfile(req_info, io.BytesIO(req_bytes))

    return buf.getvalue()


def _execute_worker_mode(
    mode: str,
    payload: dict[str, Any],
    spv_map: dict[str, bytes],
    repo_root: Path,
) -> dict[str, Any]:
    """Execute one verifier/CEGIS/self-test mode inside the Python environment that has z3."""
    if mode == "verify":
        from .verifiers import run_all_verifications

        workers = cap_workers(int(payload.get("workers", 1)))
        results = run_all_verifications(spv_map, repo_root=repo_root, workers=workers)
        return {"ok": True, "results": [r.to_dict() for r in results]}

    if mode == "cegis_synth":
        from .cegis import run_cegis_synthesis

        targets = payload.get("targets")
        timeout_ms = int(payload.get("timeout_ms", 15000))
        results = run_cegis_synthesis(target_names=targets, timeout_ms=timeout_ms)
        return {"ok": True, "results": [r.to_dict() for r in results]}

    if mode == "cegis_verify":
        from .cegis import CegisResult, verify_cegis_closed_loop

        raw_results = payload["results"]
        results: list[CegisResult] = []
        spv_pairs: dict[str, tuple[bytes, bytes]] = {}
        for item in raw_results:
            r = CegisResult.from_dict(item)
            results.append(r)
            base_k = f"cegis_{r.name}__base"
            cand_k = f"cegis_{r.name}__cand"
            if base_k in spv_map and cand_k in spv_map:
                spv_pairs[r.name] = (spv_map[base_k], spv_map[cand_k])

        verify_cegis_closed_loop(results, spv_pairs)
        return {"ok": True, "results": [r.to_dict() for r in results]}

    if mode == "self_test":
        from .mutations import verify_mutated_spvs

        results = verify_mutated_spvs(spv_map, repo_root=repo_root)
        return {"ok": True, "results": [asdict(r) for r in results]}

    if mode == "dogfood_v07":
        from .dogfood_v07 import run_v07_dogfood_verifications

        workers = cap_workers(int(payload.get("workers", 1)))
        results = run_v07_dogfood_verifications(spv_map, repo_root=repo_root, workers=workers)
        return {"ok": True, "results": [r.to_dict() for r in results]}

    raise ValueError(f"Unknown remote worker mode: {mode!r}")


def run_z3_task(
    mode: str,
    payload: dict[str, Any],
    spv_files: dict[str, bytes] | None = None,
    remote_host: str | None = None,
    include_ggml_cpp: bool = False,
    repo_root: Path = REPO_ROOT,
    timeout_sec: int = 300,
    cpp_path: Path | None = None,
) -> dict[str, Any]:
    """
    Execute a Z3-dependent task either in-process (when `remote_host is None` and `z3`
    is installed) or over SSH on `remote_host`.
    """
    spv_map = spv_files or {}
    if remote_host is None:
        if not has_local_z3():
            raise RuntimeError(
                "z3-solver is not importable in the local Python interpreter; pass --remote <ssh-host>"
            )
        out = _execute_worker_mode(mode, payload, spv_map, repo_root=repo_root)
        out["execution"] = {"host": "local", "remote_load1": None}
        return out

    host = validate_remote_host(remote_host)
    load1 = check_remote_uptime(host)
    tar_bytes = build_remote_tar_bytes(
        mode=mode,
        payload=payload,
        spv_files=spv_map,
        include_ggml_cpp=include_ggml_cpp,
        repo_root=repo_root,
        cpp_path=cpp_path,
    )
    remote_script = f"""
set -euo pipefail
WORK=$(mktemp -d /tmp/sandrune-m2-XXXXXX)
trap 'rm -rf "$WORK"' EXIT
tar -xzf - -C "$WORK"
cd "$WORK"
export PYTHONPATH="$WORK"
if command -v uv >/dev/null 2>&1; then
    UV_BIN=uv
elif [ -x /usr/local/bin/uv ]; then
    UV_BIN=/usr/local/bin/uv
else
    UV_BIN=""
fi
if [ -n "$UV_BIN" ]; then
    timeout {int(timeout_sec)}s "$UV_BIN" run --no-project --with z3-solver python3 -m tools.sandrune.verify_spirv.remote --worker remote_request.json
else
    timeout {int(timeout_sec)}s python3 -m tools.sandrune.verify_spirv.remote --worker remote_request.json
fi
""".strip()

    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, remote_script],
        input=tar_bytes,
        capture_output=True,
        timeout=timeout_sec,
    )
    stdout_text = proc.stdout.decode("utf-8", errors="replace").strip()
    stderr_text = proc.stderr.decode("utf-8", errors="replace").strip()

    if proc.returncode != 0:
        raise RuntimeError(
            f"Remote execution on {host} failed (rc={proc.returncode}):\n"
            f"stderr: {stderr_text}\nstdout: {stdout_text[-1000:]}"
        )

    # Expect final JSON line (or whole stdout JSON)
    try:
        parsed = json.loads(stdout_text)
    except json.JSONDecodeError:
        lines = [ln for ln in stdout_text.splitlines() if ln.strip().startswith("{")]
        if not lines:
            raise RuntimeError(f"No JSON payload returned by {host}: stdout={stdout_text!r}, stderr={stderr_text!r}")
        parsed = json.loads(lines[-1])

    if not parsed.get("ok"):
        raise RuntimeError(f"Remote worker error on {host}: {parsed.get('error')}\n{parsed.get('traceback', '')}")

    parsed["execution"] = {"host": host, "remote_load1": load1}
    return parsed


def _worker_main(request_path: str) -> int:
    try:
        req = json.loads(Path(request_path).read_text(encoding="utf-8"))
        spv_map: dict[str, bytes] = {}
        spv_dir = Path("spv_bundle")
        if spv_dir.is_dir():
            for p in sorted(spv_dir.glob("*.spv")):
                spv_map[p.stem] = p.read_bytes()
        res = _execute_worker_mode(
            mode=req["mode"],
            payload=req.get("payload", {}),
            spv_map=spv_map,
            repo_root=Path("."),
        )
        sys.stdout.write(json.dumps(res))
        sys.stdout.flush()
        return 0
    except Exception as exc:
        err = {"ok": False, "error": str(exc), "traceback": traceback.format_exc()}
        sys.stdout.write(json.dumps(err))
        sys.stdout.flush()
        return 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Internal remote worker entrypoint")
    ap.add_argument("--worker", required=True, help="Path to remote_request.json")
    ns = ap.parse_args(argv)
    return _worker_main(ns.worker)


if __name__ == "__main__":
    raise SystemExit(main())

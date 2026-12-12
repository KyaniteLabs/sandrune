"""
Command-Line Interface for Sandrune Compiled-SPIR-V Formal Verifier & CEGIS.

Subcommands:
  verify     Compile all 24 real Sandrune SPIR-V shaders and run all 4 formal verifier passes
  cegis      Run Z3 CEGIS bit-hack synthesis + closed-loop compiled-SPIR-V equivalence checks
  self-test  Compile & verify all 7 real GLSL mutation anti-vacuity self-tests
  all        Run verify + cegis + self-test end-to-end
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from .cegis import CegisResult, compile_cegis_closed_loop
from .compiler import DEFAULT_SHADER_DIR, REPO_ROOT, compile_shaders
from .dogfood_v07 import V07_DOGFOOD_SHADERS, compile_v07_dogfood_shaders
from .mutations import compile_mutated_shaders
from .remote import MAX_WORKERS, cap_workers, run_z3_task, validate_remote_host


def _rehydrate_cegis(raw_list: list[dict[str, Any]]) -> list[CegisResult]:
    return [CegisResult.from_dict(item) for item in raw_list]


def _run_verify(remote_host: str | None, workers: int) -> dict[str, Any]:
    t0 = time.monotonic()
    compiled = compile_shaders(workers=workers)
    spv_files = {k: cs.spv_bytes for k, cs in compiled.items()}
    res = run_z3_task(
        mode="verify",
        payload={"workers": cap_workers(workers)},
        spv_files=spv_files,
        remote_host=remote_host,
        include_ggml_cpp=True,
        repo_root=REPO_ROOT,
        timeout_sec=600,
    )
    checks = res["results"]
    n_pass = sum(1 for c in checks if c["status"] == "PASS")
    n_guarded = sum(1 for c in checks if c["status"] == "HOST-GUARDED")
    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    return {
        "ok": n_fail == 0,
        "shaders_compiled": len(compiled),
        "counts": {"pass": n_pass, "host_guarded": n_guarded, "fail": n_fail},
        "execution": res.get("execution", {}),
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
        "results": checks,
    }


def _run_cegis(
    remote_host: str | None,
    timeout_ms: int,
    target_names: list[str] | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    synth_res = run_z3_task(
        mode="cegis_synth",
        payload={"timeout_ms": timeout_ms, "targets": target_names},
        spv_files={},
        remote_host=remote_host,
        timeout_sec=300,
    )
    cegis_objs = _rehydrate_cegis(synth_res["results"])
    spv_pairs = compile_cegis_closed_loop(cegis_objs)
    spv_files: dict[str, bytes] = {}
    for name, (b_spv, c_spv) in spv_pairs.items():
        spv_files[f"cegis_{name}__base"] = b_spv
        spv_files[f"cegis_{name}__cand"] = c_spv

    ver_res = run_z3_task(
        mode="cegis_verify",
        payload={"results": [r.to_dict() for r in cegis_objs]},
        spv_files=spv_files,
        remote_host=remote_host,
        timeout_sec=300,
    )
    items = ver_res["results"]
    n_proven = sum(1 for r in items if r["proven"])
    n_spv = sum(1 for r in items if r["spv_verified"])
    all_ok = len(items) > 0 and n_proven == len(items) and n_spv == len(items)
    return {
        "ok": all_ok,
        "counts": {"total": len(items), "proven": n_proven, "spv_verified": n_spv},
        "execution": ver_res.get("execution", {}),
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
        "results": items,
    }


def _run_self_test(remote_host: str | None, workers: int) -> dict[str, Any]:
    t0 = time.monotonic()
    mutated = compile_mutated_shaders(workers=workers)
    spv_files = {k: cs.spv_bytes for k, cs in mutated.items()}
    res = run_z3_task(
        mode="self_test",
        payload={},
        spv_files=spv_files,
        remote_host=remote_host,
        include_ggml_cpp=False,
        repo_root=REPO_ROOT,
        timeout_sec=300,
    )
    items = res["results"]
    n_killed = sum(1 for m in items if m["killed"] and m["compiled_ok"] and m["spirv_val_ok"])
    return {
        "ok": len(items) > 0 and n_killed == len(items),
        "counts": {"total": len(items), "killed": n_killed},
        "execution": res.get("execution", {}),
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
        "results": items,
    }


def _run_dogfood_v07(
    remote_host: str | None,
    workers: int,
    shader_dir: Path,
    source_commit: str = "",
) -> dict[str, Any]:
    t0 = time.monotonic()
    compiled = compile_v07_dogfood_shaders(shader_dir=shader_dir, workers=workers)
    spv_files = {k: cs.spv_bytes for k, cs in compiled.items()}
    cpp_cand = shader_dir.parent / "ggml-vulkan.cpp"
    res = run_z3_task(
        mode="dogfood_v07",
        payload={"workers": cap_workers(workers)},
        spv_files=spv_files,
        remote_host=remote_host,
        include_ggml_cpp=cpp_cand.is_file(),
        repo_root=shader_dir.parent.parent.parent if cpp_cand.is_file() else REPO_ROOT,
        timeout_sec=600,
        cpp_path=cpp_cand if cpp_cand.is_file() else None,
    )
    checks = res["results"]
    n_pass = sum(1 for c in checks if c["status"] == "PASS")
    n_guarded = sum(1 for c in checks if c["status"] == "HOST-GUARDED")
    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    commit_file = shader_dir.parent / "COMMIT_SHA"
    resolved_commit = source_commit.strip() or (commit_file.read_text(encoding="utf-8").strip() if commit_file.is_file() else "")
    return {
        "ok": n_fail == 0,
        "source_commit": resolved_commit,
        "shader_dir": str(shader_dir),
        "shaders_compiled": len(compiled),
        "shader_names": sorted(V07_DOGFOOD_SHADERS.keys()),
        "counts": {"pass": n_pass, "host_guarded": n_guarded, "fail": n_fail},
        "execution": res.get("execution", {}),
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
        "results": checks,
    }


def _print_verify_human(data: dict[str, Any]) -> None:
    c = data["counts"]
    print(f"\n=== SPIR-V VERIFY ({data['shaders_compiled']} shaders, {data['elapsed_ms']:.1f}ms) ===")
    for r in data["results"]:
        print(f"  [{r['status']:12s}] {r['elapsed_ms']:7.1f}ms | {r['category']:8s} | {r['name']} | {r['details']}")
        if r.get("host_guard"):
            print(f"                 guard: {r['host_guard']}")
        if r.get("counterexample"):
            print(f"                 cex:   {r['counterexample']}")
    print(f"Verify summary: PASS={c['pass']}, HOST-GUARDED={c['host_guarded']}, FAIL={c['fail']}")


def _print_cegis_human(data: dict[str, Any]) -> None:
    c = data["counts"]
    print(f"\n=== CEGIS BIT-HACK SYNTHESIS ({c['proven']}/{c['total']} proven, {c['spv_verified']}/{c['total']} SPIR-V verified, {data['elapsed_ms']:.1f}ms) ===")
    for r in data["results"]:
        b_ops = (r.get("spv_baseline_ops") or {}).get("total_exec_ops", "-")
        c_ops = (r.get("spv_cand_ops") or {}).get("total_exec_ops", "-")
        status = "VERIFIED" if (r["proven"] and r["spv_verified"]) else "FAILED"
        print(f"  [{status:8s}] {r['name']} (len={r['synthesized_len']}, unsat<={r['minimal_unsat_len']}, iters={r['cegis_iters']}, exec_ops: {b_ops} -> {c_ops})")
        print(f"             expr: {r['glsl_expr']}" + (f"  bias={r['bias_fp16']}" if r.get("bias_fp16") is not None else ""))
        print(f"             spv:  {r['spv_details']}")


def _print_selftest_human(data: dict[str, Any]) -> None:
    c = data["counts"]
    print(f"\n=== MUTATION SELF-TESTS ({c['killed']}/{c['total']} killed, {data['elapsed_ms']:.1f}ms) ===")
    for m in data["results"]:
        st = "KILLED" if m["killed"] else "SURVIVED"
        print(f"  [{st:8s}] {m['elapsed_ms']:7.1f}ms | {m['name']} ({m['shader']}) -> {m['verifier_status']}")
        print(f"             mut: {m['mutation_desc']}")
        print(f"             cex: {m['counterexample']}")


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--remote",
        default=None,
        help="SSH host for Z3/CEGIS offload (e.g. gpu-worker.example; hosts in SANDRUNE_VERIFY_BANNED_HOSTS rejected)",
    )
    common.add_argument("--workers", type=int, default=MAX_WORKERS, help=f"Worker cap <= {MAX_WORKERS} (clamped automatically)")
    common.add_argument("--json", action="store_true", help="Emit machine-readable JSON on stdout")
    common.add_argument("--timeout-ms", type=int, default=15000, help="Per-check Z3 timeout in ms (for cegis)")

    ap = argparse.ArgumentParser(
        prog="python3 -m tools.sandrune.verify_spirv",
        description="Sandrune Compiled-SPIR-V Formal Verifier & CEGIS Bit-Hack Synthesizer",
    )
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("verify", parents=[common], help="Verify all 24 compiled Sandrune SPIR-V shaders")
    p_cegis = sub.add_parser("cegis", parents=[common], help="Run CEGIS bit-hack synthesis & closed-loop SPIR-V check")
    p_cegis.add_argument("--target", action="append", dest="targets", default=None, help="Optional CEGIS target filter")
    sub.add_parser("self-test", parents=[common], help="Run real compiled-GLSL mutation anti-vacuity self-tests")
    sub.add_parser("all", parents=[common], help="Run verify + cegis + self-test")
    p_dogfood = sub.add_parser("dogfood-v07", parents=[common], help="Compile & formally verify v0.7 shader directory")
    p_dogfood.add_argument(
        "--shader-dir",
        default=str(DEFAULT_SHADER_DIR),
        help="Path to v0.7 vulkan-shaders directory (default: current worktree vulkan-shaders)",
    )
    p_dogfood.add_argument("--source-commit", default="", help="Optional source commit SHA recorded in JSON output")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    remote_host: str | None = None
    if args.remote is not None:
        try:
            remote_host = validate_remote_host(args.remote)
        except ValueError as exc:
            sys.stderr.write(f"Error: {exc}\n")
            return 2

    workers = cap_workers(args.workers)
    if args.workers > MAX_WORKERS and not args.json:
        sys.stderr.write(f"Note: clamping --workers {args.workers} -> {workers} (max {MAX_WORKERS})\n")

    try:
        if args.command == "verify":
            out = _run_verify(remote_host, workers)
            if args.json:
                print(json.dumps(out, indent=2))
            else:
                _print_verify_human(out)
            return 0 if out["ok"] else 1

        if args.command == "cegis":
            out = _run_cegis(remote_host, args.timeout_ms, getattr(args, "targets", None))
            if args.json:
                print(json.dumps(out, indent=2))
            else:
                _print_cegis_human(out)
            return 0 if out["ok"] else 1

        if args.command == "self-test":
            out = _run_self_test(remote_host, workers)
            if args.json:
                print(json.dumps(out, indent=2))
            else:
                _print_selftest_human(out)
            return 0 if out["ok"] else 1

        if args.command == "dogfood-v07":
            out = _run_dogfood_v07(remote_host, workers, Path(args.shader_dir), getattr(args, "source_commit", ""))
            if args.json:
                print(json.dumps(out, indent=2))
            else:
                _print_verify_human(out)
            return 0 if out["ok"] else 1

        if args.command == "all":
            v_out = _run_verify(remote_host, workers)
            c_out = _run_cegis(remote_host, args.timeout_ms, None)
            s_out = _run_self_test(remote_host, workers)
            bundle = {
                "ok": v_out["ok"] and c_out["ok"] and s_out["ok"],
                "verify": v_out,
                "cegis": c_out,
                "self_test": s_out,
            }
            if args.json:
                print(json.dumps(bundle, indent=2))
            else:
                _print_verify_human(v_out)
                _print_cegis_human(c_out)
                _print_selftest_human(s_out)
                print(f"\nOVERALL M2 STATUS: {'ALL GATES PASS' if bundle['ok'] else 'FAILED'}")
            return 0 if bundle["ok"] else 1

        ap.print_help()
        return 2
    except Exception as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}))
        else:
            sys.stderr.write(f"Error: {exc}\n")
        return 1

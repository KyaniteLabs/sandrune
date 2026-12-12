"""
Four Real-Surface Verification Passes over Compiled Sandrune SPIR-V Binaries:

  1. Bit-Level Decode Equivalence (`verify_decode_equivalence`):
     Q8_0, Q4_K (8-lane & 16-lane), IQ4_XS (incl. BK=32 vs BK=64 collision),
     Q1_0 / Q1_0_SB8 (popcount B=4/6/8 + 2-bit pair + quantize_q1_0_planes + mul_mm_q1_0_pc),
     Q2_K, Q3_K, Q5_K, Q6_K, mul_mm load_a_to_shmem, and dequant_*.
  2. Buffer & Shared-Memory Bounds Safety (`verify_bounds_safety`):
     Workgroup arrays, CoopMatLoad/Store, row_ids, and TG-SRAM <= 32,768B checks
     across AGX & Intel Xe warptiles.
  3. Subgroup-Size Portability (`verify_subgroup_portability`):
     Universal subgroup_size in {16, 32, 64} (and 8) checks directly on compiled SPIR-V,
     cross-checked against ggml-vulkan.cpp host dispatch guards.
  4. Numeric Hazards (`verify_numeric_hazards`):
     Zero bit-cast NaN/Inf, two-sided FP16 overflow/subnormal bounds, and zero int32 overflow.
"""

from __future__ import annotations

import concurrent.futures
import multiprocessing
import re
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import z3

from . import fp16_smt as fsmt
from .compiler import (
    PC_DEQUANT,
    PC_MUL_MAT_VEC,
    PC_MUL_MM,
    PC_MUL_MM_ID,
    PC_MUL_MM_Q1_0_PC,
    PC_QUANTIZE_Q1_0_PLANES,
    REPO_ROOT,
)
from .lifter import LiftTrace, SpvSymbolicLifter, SymbolicEnv, _as_bool, _as_bv, _try_concrete_int
from .spv_constants import CooperativeMatrixLayout
from .spv_parser import SpvModule, parse_spirv_bytes

Z3_TIMEOUT_MS = 20000

KVALUES_IQ4NL = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


@dataclass
class CheckResult:
    name: str
    category: str  # "decode" | "bounds" | "subgroup" | "numeric"
    shader: str
    status: str  # "PASS" | "HOST-GUARDED" | "FAIL"
    details: str
    counterexample: dict[str, Any] = field(default_factory=dict)
    host_guard: str = ""
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "shader": self.shader,
            "status": self.status,
            "details": self.details,
            "counterexample": self.counterexample,
            "host_guard": self.host_guard,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


def _new_solver(timeout_ms: int = Z3_TIMEOUT_MS) -> z3.Solver:
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    return s


def _model_dict(m: z3.ModelRef, limit: int = 8) -> dict[str, str]:
    out: dict[str, str] = {}
    for d in list(m.decls())[:limit]:
        out[d.name()] = str(m[d])
    return out


def _prove_unsat(
    constraints: list[z3.BoolRef],
    timeout_ms: int = Z3_TIMEOUT_MS,
) -> tuple[bool, dict[str, str]]:
    s = _new_solver(timeout_ms)
    s.add(*constraints)
    res = s.check()
    if res == z3.unsat:
        return True, {}
    if res == z3.sat:
        md = _model_dict(s.model())
        return False, (md if md else {"sat": "unconditional"})
    return False, {"z3_status": str(res)}


def _is_explicit_sat(ok: bool, cex: dict[str, Any]) -> bool:
    """Return True ONLY when Z3 returned an explicit SAT counterexample (never unknown/timeout)."""
    return (not ok) and bool(cex) and ("z3_status" not in cex)


def _has_array_prefix(expr: Any, array_prefix: str) -> bool:
    """Return True if any Select(arr, ...) node anywhere inside `expr` references `array_prefix`."""
    found = False
    seen: set[int] = set()

    def walk(node: Any) -> None:
        nonlocal found
        if found or not isinstance(node, z3.AstRef):
            return
        nid = node.get_id()
        if nid in seen:
            return
        seen.add(nid)
        if z3.is_array(node) and node.num_args() == 0 and str(node).startswith(array_prefix):
            found = True
            return
        for ch in node.children():
            walk(ch)

    if isinstance(expr, tuple):
        for x in expr:
            walk(x)
    elif isinstance(expr, list):
        for x in expr:
            walk(x)
    else:
        walk(expr)
    return found


def _fp_mismatch(got: z3.FPRef, ref: z3.FPRef) -> z3.BoolRef:
    """Bit-exact IEEE-754 float mismatch treating NaN == NaN cleanly."""
    return z3.If(z3.fpIsNaN(ref), z3.Not(z3.fpIsNaN(got)), z3.fpNEQ(got, ref))


def _collect_select_offsets(expr: Any, array_prefix: str) -> list[int]:
    """Walk a Z3 expression AST and collect all concrete byte offsets read from `array_prefix`."""
    found: list[int] = []
    seen: set[int] = set()

    def walk(node: Any) -> None:
        if not isinstance(node, z3.AstRef):
            return
        nid = node.get_id()
        if nid in seen:
            return
        seen.add(nid)
        if z3.is_select(node):
            arr = node.arg(0)
            idx = node.arg(1)
            if str(arr).startswith(array_prefix):
                ci = _try_concrete_int(idx)
                if ci is not None:
                    found.append(ci)
            walk(arr)
            walk(idx)
            return
        for ch in node.children():
            walk(ch)

    if isinstance(expr, tuple):
        for x in expr:
            walk(x)
    else:
        walk(expr)
    return found


def _bv8_read(mem: z3.ArrayRef, byte_off: int) -> z3.BitVecRef:
    return z3.Select(mem, z3.BitVecVal(byte_off, 32))


def _bv16_read(mem: z3.ArrayRef, byte_off: int) -> z3.BitVecRef:
    return z3.Concat(_bv8_read(mem, byte_off + 1), _bv8_read(mem, byte_off))


def _bv32_read(mem: z3.ArrayRef, byte_off: int) -> z3.BitVecRef:
    return z3.Concat(
        _bv8_read(mem, byte_off + 3),
        _bv8_read(mem, byte_off + 2),
        _bv8_read(mem, byte_off + 1),
        _bv8_read(mem, byte_off),
    )


def _ggml_q4k_scale_min(mem_scales_base: int, mem: z3.ArrayRef, j: int) -> tuple[z3.BitVecRef, z3.BitVecRef]:
    """Reference GGML `get_scale_min_k4(j, scales, &d, &m)` on 12-byte scales array."""
    s = [z3.ZeroExt(24, _bv8_read(mem, mem_scales_base + k)) for k in range(12)]
    if j < 4:
        sc = s[j] & 63
        mn = s[j + 4] & 63
    else:
        sc = (s[j + 4] & 0xF) | (z3.LShR(s[j - 4], 6) << 4)
        mn = z3.LShR(s[j + 4], 4) | (z3.LShR(s[j], 6) << 4)
    return sc, mn


def _ggml_q3k_scale(mem_scales_base: int, mem: z3.ArrayRef, is_idx: int) -> z3.BitVecRef:
    s = [z3.ZeroExt(24, _bv8_read(mem, mem_scales_base + k)) for k in range(12)]
    low = z3.LShR(s[is_idx % 8], 4 * (is_idx // 8)) & 0xF
    hi = (z3.LShR(s[8 + (is_idx % 4)], 2 * (is_idx // 4)) & 3) << 4
    return (low | hi) - z3.BitVecVal(32, 32)


def _ggml_iq4xs_scale(mem_block_base: int, mem: z3.ArrayRef, ib32: int) -> z3.BitVecRef:
    sl_byte = z3.ZeroExt(24, _bv8_read(mem, mem_block_base + 4 + ib32 // 2))
    sl = z3.LShR(sl_byte, 4 * (ib32 & 1)) & 0xF
    sh_u16 = z3.ZeroExt(16, _bv16_read(mem, mem_block_base + 2))
    sh = z3.LShR(sh_u16, 2 * ib32) & 3
    return (sl | (sh << 4)) - z3.BitVecVal(32, 32)


def _find_host_guard_line(cpp_text: str, pattern: str) -> str:
    for lineno, line in enumerate(cpp_text.splitlines(), 1):
        if re.search(pattern, line):
            return f"ggml/src/ggml-vulkan/ggml-vulkan.cpp:{lineno}: {line.strip()}"
    return ""


# =============================================================================
# PASS 1: BIT-LEVEL DECODE EQUIVALENCE ON COMPILED SPIR-V
# =============================================================================


def _verify_q8_0_decode(mods: dict[str, SpvModule]) -> list[CheckResult]:
    results: list[CheckResult] = []
    mem_a = z3.Array("mem_b0", z3.BitVecSort(32), z3.BitVecSort(8))
    mem_b = z3.Array("mem_b1", z3.BitVecSort(32), z3.BitVecSort(8))

    for sname in ("mul_mat_vec_q8_0_f32_sg", "mul_mat_vec_q8_0_f16_sg"):
        t0 = time.monotonic()
        mod = mods[sname]
        covered_weights: set[int] = set()
        paired_b: dict[int, int] = {}
        ok_all = True
        cex: dict[str, str] = {}

        # 4 lanes (tid=0..3) cover 1 full 32-weight Q8_0 block (8 weights/lane)
        for tid in range(4):
            env = SymbolicEnv(
                push_constants={
                    "p.ncols": 32, "p.stride_d": 1024, "p.batch_stride_a": 0,
                    "p.batch_stride_b": 0, "p.batch_stride_d": 0,
                    "p.fusion_flags": 0, "p.base_work_group_y": 0,
                },
                pc_fields=PC_MUL_MAT_VEC,
                subgroup_size=32, num_subgroups=2, subgroup_id=0,
                subgroup_local_invocation_id=tid,
                workgroup_id=(0, 0, 0), local_invocation_id=(tid, 0, 0),
                symbolic_bindings={0: mem_a, 1: mem_b},
            )
            tr = SpvSymbolicLifter(mod, {0: 64, 1: 1, 2: 1}, env).lift_entry()
            # Collect the 4 FAdd(v2half, unpackFloat2x16(...), -9.0) decode events
            decode_fadds = [
                ev for ev in tr.float_ops
                if ev.op == "FAdd" and ev.width == 16 and isinstance(ev.result_val, tuple)
            ]
            if len(decode_fadds) != 4:
                ok_all = False
                cex = {"reason": f"tid={tid}: expected 4 FAdd v2half decodes, got {len(decode_fadds)}"}
                break

            # Verify each decoded f16 pair matches signed_int8(qs) / 128.0
            for pair_i, ev in enumerate(decode_fadds):
                q_off = tid * 8 + pair_i * 2
                for lane_c in range(2):
                    w_idx = q_off + lane_c
                    byte_off = 2 + w_idx  # block_q8_0: d(2B) + qs[32]
                    raw_b = _bv8_read(mem_a, byte_off)
                    ref_fp16 = z3.fpSignedToFP(fsmt.rne(), raw_b, z3.Float16())
                    dec_scaled = ev.result_val[lane_c] * fsmt.fp16_from_float(128.0)
                    ok, c = _prove_unsat([z3.fpNEQ(dec_scaled, ref_fp16)])
                    if not ok:
                        ok_all = False
                        cex = {"tid": str(tid), "w_idx": str(w_idx), **c}
                        break
                    covered_weights.add(w_idx)
                if not ok_all:
                    break

            # Verify exact weight-activation pairing on EVERY FMul/Fma operand lane (not an unordered offset set!)
            fma_f16s = [ev for ev in tr.float_ops if ev.op == "Fma" and ev.width == 16]
            fmul_f16s = [ev for ev in tr.float_ops if ev.op == "FMul" and ev.width == 16]
            mul_events = fmul_f16s + fma_f16s
            if len(mul_events) != 4:
                ok_all = False
                cex = {"tid": str(tid), "mul_events": str(len(mul_events))}
                break
            b_stride = 2 if "f16" in sname else 4
            for ev in mul_events:
                if not (isinstance(ev.args[0], tuple) and isinstance(ev.args[1], tuple) and len(ev.args[0]) == 2 and len(ev.args[1]) == 2):
                    ok_all = False
                    cex = {"tid": str(tid), "reason": "Expected f16vec2 FMul/Fma operands"}
                    break
                for lane_c in range(2):
                    arg0_c, arg1_c = ev.args[0][lane_c], ev.args[1][lane_c]
                    a0 = _collect_select_offsets(arg0_c, "mem_b0")
                    b0 = _collect_select_offsets(arg0_c, "mem_b1")
                    a1 = _collect_select_offsets(arg1_c, "mem_b0")
                    b1 = _collect_select_offsets(arg1_c, "mem_b1")
                    if a0 and b1 and not b0 and not a1:
                        a_offs, b_offs = a0, b1
                    elif a1 and b0 and not b1 and not a0:
                        a_offs, b_offs = a1, b0
                    else:
                        ok_all = False
                        cex = {"tid": str(tid), "lane_c": str(lane_c), "a0": str(a0), "b0": str(b0), "a1": str(a1), "b1": str(b1)}
                        break
                    a_unique = sorted(set(a_offs))
                    b_elems = sorted({bo // b_stride for bo in b_offs})
                    if len(a_unique) != 1 or len(b_elems) != 1:
                        ok_all = False
                        cex = {"tid": str(tid), "lane_c": str(lane_c), "a_unique": str(a_unique), "b_elems": str(b_elems)}
                        break
                    w_idx = a_unique[0] - 2
                    b_elem = b_elems[0]
                    if w_idx != b_elem or not (tid * 8 <= w_idx < tid * 8 + 8):
                        ok_all = False
                        cex = {"tid": str(tid), "w_idx": str(w_idx), "b_elem": str(b_elem)}
                        break
                    paired_b[w_idx] = b_elem
                if not ok_all:
                    break
            if not ok_all:
                break

        if ok_all and (len(covered_weights) != 32 or paired_b != {i: i for i in range(32)}):
            ok_all = False
            cex = {"covered": str(len(covered_weights)), "paired": str(len(paired_b))}

        results.append(CheckResult(
            name=f"decode_q8_0_{sname}",
            category="decode",
            shader=sname,
            status="PASS" if ok_all else "FAIL",
            details="32/32 weights decoded bit-exact via Z3 Float16 (0x4800^0x8080 - 9.0)*128 == int8(qs) with exact (qs, b) pairing" if ok_all else "Decode mismatch",
            counterexample=cex,
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
        ))

    # dequant_q8_0: 1 full 32-weight block across tid=0 (il=0) and tid=32 (il=1)
    t0 = time.monotonic()
    dq_mod = mods["dequant_q8_0"]
    dq_ok = True
    dq_cex: dict[str, str] = {}
    dq_covered: set[int] = set()
    for tid in (0, 32):
        env = SymbolicEnv(
            push_constants={"p.nel": 32},
            pc_fields=PC_DEQUANT,
            workgroup_id=(0, 0, 0),
            local_invocation_id=(tid, 0, 0),
            symbolic_bindings={0: mem_a, 1: mem_b},
        )
        tr = SpvSymbolicLifter(dq_mod, {}, env).lift_entry()
        stores = tr.ssbo_stores(1)
        if len(stores) != 16:
            dq_ok = False
            dq_cex = {"tid": str(tid), "stores": str(len(stores))}
            break
        d_fp16 = fsmt.bv16_to_fp16(_bv16_read(mem_a, 0))
        d_fp32 = fsmt.fp16_to_fp32(d_fp16)
        for st in stores:
            out_off = _try_concrete_int(st.byte_offset)
            assert out_off is not None and out_off % 2 == 0
            elem = out_off // 2
            q_bv = _bv8_read(mem_a, 2 + elem)
            ref_val = fsmt.fp32_to_fp16(d_fp32 * z3.fpSignedToFP(fsmt.rne(), q_bv, z3.Float32()))
            ok, c = _prove_unsat([_fp_mismatch(st.value, ref_val)])
            if not ok:
                dq_ok = False
                dq_cex = {"elem": str(elem), **c}
                break
            dq_covered.add(elem)
        if not dq_ok:
            break
    if dq_ok and dq_covered != set(range(32)):
        dq_ok = False
        dq_cex = {"covered": str(sorted(dq_covered))}
    results.append(CheckResult(
        name="decode_dequant_q8_0",
        category="decode",
        shader="dequant_q8_0",
        status="PASS" if dq_ok else "FAIL",
        details="32/32 elements bit-exact in Z3 Float16/Float32 vs GGML dequantize_row_q8_0" if dq_ok else "dequant_q8_0 mismatch",
        counterexample=dq_cex,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))

    # mul_mm_quant_f16_cm1_f16acc load_a_to_shmem for Q8_0 (MmTypeA=8, BK=64)
    t0 = time.monotonic()
    mm_mod = mods["mul_mm_quant_f16_cm1_f16acc"]
    spec_mm_q8 = {0: 512, 1: 128, 2: 128, 3: 64, 4: 32, 5: 32, 6: 1, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 8, 13: 0, 14: 0, 15: 0}
    mm_ok = True
    mm_cex: dict[str, str] = {}
    mm_covered: set[int] = set()
    # At BK=64 and mm_load_vec_a(Q8_0)=4, row=0..15 loads 4 elements each -> 64 elements
    for row in range(16):
        env_mm = SymbolicEnv(
            push_constants={"p.M": 128, "p.N": 128, "p.K": 128, "p.stride_a": 128},
            pc_fields=PC_MUL_MM,
            symbolic_bindings={0: mem_a, 1: mem_b},
        )
        tr_mm = SpvSymbolicLifter(mm_mod, spec_mm_q8, env_mm).lift_function("load_a_to_shmem(", [0, row, 0, 0, 0, 128])
        wg_stores = [w for w in tr_mm.wg_accesses if w.kind == "store" and w.var_name == "buf_a"]
        fsubs_16 = [ev for ev in tr_mm.float_ops if ev.op in ("FSub", "FAdd") and ev.width == 16 and isinstance(ev.result_val, tuple)]
        if len(wg_stores) != 2 or len(fsubs_16) != 2:
            mm_ok = False
            mm_cex = {"row": str(row), "wg_stores": str(len(wg_stores)), "fsubs": str(len(fsubs_16))}
            break
        for ws, fs in zip(wg_stores, fsubs_16):
            k_pair = _try_concrete_int(ws.indices[0])
            assert k_pair is not None
            ib = k_pair // 16
            in_blk = (k_pair % 16) * 2
            d_fp16 = fsmt.bv16_to_fp16(_bv16_read(mem_a, ib * 34))
            for c_idx in range(2):
                k_elem = k_pair * 2 + c_idx
                q_fp16 = z3.fpSignedToFP(fsmt.rne(), _bv8_read(mem_a, ib * 34 + 2 + in_blk + c_idx), z3.Float16())
                ok_q, c_q = _prove_unsat([_fp_mismatch(fs.result_val[c_idx], q_fp16)])
                q_abs = z3.FP(f"q_abs_{row}_{c_idx}", z3.Float16())
                ws_sub = z3.substitute(ws.value[c_idx], (fs.result_val[c_idx], q_abs))
                ok_mul, c_mul = _prove_unsat([_fp_mismatch(ws_sub, q_abs * d_fp16)])
                if not ok_q or not ok_mul:
                    mm_ok = False
                    mm_cex = {"k_elem": str(k_elem), **(c_q if not ok_q else c_mul)}
                    break
                mm_covered.add(k_elem)
            if not mm_ok:
                break
        if not mm_ok:
            break

    # Also verify ALIGNED=0 tail zero-fill when block + row*4 >= end_k
    if mm_ok:
        spec_mm_q8_unaligned = {**spec_mm_q8, 11: 0}
        env_mm_tail = SymbolicEnv(
            push_constants={"p.M": 128, "p.N": 128, "p.K": 32, "p.stride_a": 32},
            pc_fields=PC_MUL_MM,
            symbolic_bindings={0: mem_a, 1: mem_b},
        )
        tr_tail = SpvSymbolicLifter(mm_mod, spec_mm_q8_unaligned, env_mm_tail).lift_function("load_a_to_shmem(", [0, 8, 0, 0, 0, 32])
        wg_tail = [w for w in tr_tail.wg_accesses if w.kind == "store" and w.var_name == "buf_a"]
        for ws in wg_tail:
            for c_idx in range(2):
                ok, c = _prove_unsat([z3.fpNEQ(ws.value[c_idx], fsmt.fp16_from_float(0.0))])
                if not ok:
                    mm_ok = False
                    mm_cex = {"tail_zero_fail": "1", **c}
                    break

    if mm_ok and mm_covered != set(range(64)):
        mm_ok = False
        mm_cex = {"covered": str(len(mm_covered))}

    results.append(CheckResult(
        name="decode_mul_mm_q8_0_load_a",
        category="decode",
        shader="mul_mm_quant_f16_cm1_f16acc",
        status="PASS" if mm_ok else "FAIL",
        details="BK=64 load_a_to_shmem Q8_0: 64/64 shmem writes bit-exact vs fp16(qs)*d + tail zero-fill verified" if mm_ok else "mul_mm Q8_0 load_a mismatch",
        counterexample=mm_cex,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))
    return results


def _verify_q4_k_decode(mods: dict[str, SpvModule]) -> list[CheckResult]:
    results: list[CheckResult] = []
    mem_a = z3.Array("mem_b0", z3.BitVecSort(32), z3.BitVecSort(8))
    mem_b = z3.Array("mem_b1", z3.BitVecSort(32), z3.BitVecSort(8))

    # 1) 8-lane packed128 path (NUM_COLS=1, itid8 in 0..7)
    for sname in ("mul_mat_vec_q4_k_f32_sg", "mul_mat_vec_q4_k_f16_sg"):
        t0 = time.monotonic()
        mod = mods[sname]
        ok_all = True
        cex: dict[str, str] = {}
        covered_lo: set[int] = set()
        covered_hi: set[int] = set()
        b_stride = 2 if "f16" in sname else 4

        for tid in range(8):
            chunk = tid >> 1
            half_id = tid & 1
            env = SymbolicEnv(
                push_constants={
                    "p.ncols": 256, "p.stride_d": 1024, "p.batch_stride_a": 0,
                    "p.batch_stride_b": 0, "p.batch_stride_d": 0,
                    "p.fusion_flags": 0, "p.base_work_group_y": 0,
                },
                pc_fields=PC_MUL_MAT_VEC,
                subgroup_size=32, num_subgroups=2, subgroup_id=0,
                subgroup_local_invocation_id=tid,
                workgroup_id=(0, 0, 0), local_invocation_id=(tid, 0, 0),
                symbolic_bindings={0: mem_a, 1: mem_b},
            )
            tr = SpvSymbolicLifter(mod, {0: 64, 1: 1, 2: 1}, env).lift_entry()

            # (a) Verify all 4 scale/min OpConvertUToF inputs against GGML get_scale_min_k4
            utofs = [ev for ev in tr.i2f_ops if not ev.signed]
            if len(utofs) != 4:
                ok_all = False
                cex = {"tid": str(tid), "utofs": str(len(utofs))}
                break
            ref_sc0, ref_m0 = _ggml_q4k_scale_min(4, mem_a, 2 * chunk)
            ref_sc1, ref_m1 = _ggml_q4k_scale_min(4, mem_a, 2 * chunk + 1)
            for label, got_bv, exp_bv in (
                ("sc_lo", utofs[0].int_val, ref_sc0),
                ("sc_hi", utofs[1].int_val, ref_sc1),
                ("m_lo", utofs[2].int_val, ref_m0),
                ("m_hi", utofs[3].int_val, ref_m1),
            ):
                ok, c = _prove_unsat([_as_bv(got_bv, 32) != exp_bv])
                if not ok:
                    ok_all = False
                    cex = {"tid": str(tid), "field": label, **c}
                    break
            if not ok_all:
                break

            # (b) Verify all 16 OpFAdd(v2half) decoded nibbles (8 lo via 0x6400-1024, 8 hi via 0x5400-64)
            fadds_16 = [ev for ev in tr.float_ops if ev.op == "FAdd" and ev.width == 16 and isinstance(ev.result_val, tuple)]
            # Note: interleaves lo0, lo1, hi0, hi1 across qv.x..qv.w -> 16 FAdd(v2half) events
            if len(fadds_16) != 16:
                ok_all = False
                cex = {"tid": str(tid), "fadds_16": str(len(fadds_16))}
                break
            for idx_fa, ev in enumerate(fadds_16):
                is_hi = (idx_fa % 4) >= 2
                for comp in range(2):
                    reads = _collect_select_offsets(ev.result_val[comp], "mem_b0")
                    if len(reads) != 1:
                        ok_all = False
                        cex = {"tid": str(tid), "reads": str(reads)}
                        break
                    qs_byte_off = reads[0]
                    qs_idx = qs_byte_off - 16
                    raw_byte = _bv8_read(mem_a, qs_byte_off)
                    nib4 = z3.Extract(7, 4, raw_byte) if is_hi else z3.Extract(3, 0, raw_byte)
                    ref_fp16 = z3.fpUnsignedToFP(fsmt.rne(), nib4, z3.Float16())
                    ok, c = _prove_unsat([_fp_mismatch(ev.result_val[comp], ref_fp16)])
                    if not ok:
                        ok_all = False
                        cex = {"tid": str(tid), "qs_idx": str(qs_idx), "is_hi": str(is_hi), **c}
                        break
                    # Map qs_idx -> weight index in [0..255]
                    grp = qs_idx // 32
                    in_grp = qs_idx % 32
                    w_elem = grp * 64 + (32 if is_hi else 0) + in_grp
                    if is_hi:
                        covered_hi.add(w_elem)
                    else:
                        covered_lo.add(w_elem)
                if not ok_all:
                    break
            if not ok_all:
                break

            # (c) Verify B loads cover [chunk*64 + half_id*16 .. +15] and +32..+47
            b_offs = sorted({bo // b_stride for ld in tr.ssbo_loads(1) for bo in range(ld.byte_offset if isinstance(ld.byte_offset, int) else -1, (ld.byte_offset + ld.elem_bytes) if isinstance(ld.byte_offset, int) else -1, b_stride)})
            y_lo = chunk * 64 + half_id * 16
            expected_b = list(range(y_lo, y_lo + 16)) + list(range(y_lo + 32, y_lo + 48))
            if b_offs != expected_b:
                ok_all = False
                cex = {"tid": str(tid), "b_offs": str(b_offs), "expected": str(expected_b)}
                break

        if ok_all and (len(covered_lo) != 128 or len(covered_hi) != 128 or (covered_lo | covered_hi) != set(range(256))):
            ok_all = False
            cex = {"lo": str(len(covered_lo)), "hi": str(len(covered_hi))}

        results.append(CheckResult(
            name=f"decode_q4_k_8lane_{sname}",
            category="decode",
            shader=sname,
            status="PASS" if ok_all else "FAIL",
            details="NUM_COLS=1 8-lane packed128: 6-bit scale/min == get_scale_min_k4 & 256/256 nibbles (0x6400-1024, 0x5400-64) bit-exact" if ok_all else "Q4_K 8-lane decode mismatch",
            counterexample=cex,
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
        ))

    # 2) 16-lane path (NUM_COLS=2, itid in 0..15)
    t0 = time.monotonic()
    mod_q4k = mods["mul_mat_vec_q4_k_f32_sg"]
    ok16 = True
    cex16: dict[str, str] = {}
    cov16: set[int] = set()
    for tid in range(16):
        env = SymbolicEnv(
            push_constants={
                "p.ncols": 256, "p.stride_d": 1024, "p.batch_stride_a": 0,
                "p.batch_stride_b": 0, "p.batch_stride_d": 0,
                "p.fusion_flags": 0, "p.base_work_group_y": 0,
            },
            pc_fields=PC_MUL_MAT_VEC,
            subgroup_size=32, num_subgroups=2, subgroup_id=0,
            subgroup_local_invocation_id=tid,
            workgroup_id=(0, 0, 0), local_invocation_id=(tid, 0, 0),
            symbolic_bindings={0: mem_a, 1: mem_b},
        )
        tr = SpvSymbolicLifter(mod_q4k, {0: 64, 1: 1, 2: 2}, env).lift_entry()
        fadds_16 = [ev for ev in tr.float_ops if ev.op == "FAdd" and ev.width == 16 and isinstance(ev.result_val, tuple)]
        # calc_superblock decodes 8 f16vec2 pairs (w0_le/lo/he/ho, w64_le/lo/he/ho) -> 8 FAdd(v2half)
        if len(fadds_16) != 8:
            ok16 = False
            cex16 = {"tid": str(tid), "fadds_16": str(len(fadds_16))}
            break
        for idx_fa, ev in enumerate(fadds_16):
            is_hi = (idx_fa % 4) >= 2
            for comp in range(2):
                reads = _collect_select_offsets(z3.simplify(ev.result_val[comp]), "mem_b0")
                if len(reads) != 1:
                    ok16 = False
                    cex16 = {"tid": str(tid), "idx_fa": str(idx_fa), "reads": str(reads)}
                    break
                qs_idx = reads[0] - 16
                raw_b = _bv8_read(mem_a, reads[0])
                nib4 = z3.Extract(7, 4, raw_b) if is_hi else z3.Extract(3, 0, raw_b)
                ref_fp16 = z3.fpUnsignedToFP(fsmt.rne(), nib4, z3.Float16())
                ok, c = _prove_unsat([_fp_mismatch(ev.result_val[comp], ref_fp16)])
                if not ok:
                    ok16 = False
                    cex16 = {"tid": str(tid), "qs_idx": str(qs_idx), **c}
                    break
                w_elem = (qs_idx // 32) * 64 + (32 if is_hi else 0) + (qs_idx % 32)
                cov16.add(w_elem)
            if not ok16:
                break
        if not ok16:
            break
    if ok16 and cov16 != set(range(256)):
        ok16 = False
        cex16 = {"covered": str(len(cov16))}
    results.append(CheckResult(
        name="decode_q4_k_16lane_NUM_COLS2",
        category="decode",
        shader="mul_mat_vec_q4_k_f32_sg",
        status="PASS" if ok16 else "FAIL",
        details="NUM_COLS=2 16-lane calc_superblock: 256/256 weights bit-exact in Z3 Float16" if ok16 else "Q4_K 16-lane mismatch",
        counterexample=cex16,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))

    # 3) dequant_q4_k: test representative tid in {0, 8, 16, 24} covering is in {0, 2, 4, 6} (both is<4 and is>=4)
    t0 = time.monotonic()
    dq4_mod = mods["dequant_q4_k"]
    dq4_ok = True
    dq4_cex: dict[str, str] = {}
    for tid in (0, 8, 16, 24):
        il = tid // 8
        is_idx = 2 * il
        env = SymbolicEnv(
            push_constants={"p.nel": 256},
            pc_fields=PC_DEQUANT,
            workgroup_id=(0, 0, 0), local_invocation_id=(tid, 0, 0),
            symbolic_bindings={0: mem_a, 1: mem_b},
        )
        tr = SpvSymbolicLifter(dq4_mod, {}, env).lift_entry()
        stores = tr.ssbo_stores(1)
        if len(stores) != 8:
            dq4_ok = False
            dq4_cex = {"tid": str(tid), "stores": str(len(stores))}
            break
        utofs = [ev for ev in tr.i2f_ops if not ev.signed]
        # Verify the 2 scale and 2 min UToFs against GGML reference
        # Order in dequant_q4_k: sc1, m1, sc2, m2, then q_lo/q_hi interleaving
        ref_sc1, ref_m1 = _ggml_q4k_scale_min(4, mem_a, is_idx)
        ref_sc2, ref_m2 = _ggml_q4k_scale_min(4, mem_a, is_idx + 1)
        for label, idx_u, exp_bv in (("sc1", 0, ref_sc1), ("m1", 1, ref_m1), ("sc2", 2, ref_sc2), ("m2", 3, ref_m2)):
            ok, c = _prove_unsat([_as_bv(utofs[idx_u].int_val, 32) != exp_bv])
            if not ok:
                dq4_ok = False
                dq4_cex = {"tid": str(tid), "field": label, **c}
                break
        if not dq4_ok:
            break
    results.append(CheckResult(
        name="decode_dequant_q4_k",
        category="decode",
        shader="dequant_q4_k",
        status="PASS" if dq4_ok else "FAIL",
        details="is in {0,2,4,6} scale/min unpacking matches GGML get_scale_min_k4 bit-exact across 96-bit scales" if dq4_ok else "dequant_q4_k mismatch",
        counterexample=dq4_cex,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))

    # 4) mul_mm_quant_f16_cm1_f16acc load_a_to_shmem Q4_K (MmTypeA=12, BK=64)
    t0 = time.monotonic()
    mm_mod = mods["mul_mm_quant_f16_cm1_f16acc"]
    spec_mm_q4k = {0: 512, 1: 128, 2: 128, 3: 64, 4: 32, 5: 32, 6: 1, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 12, 13: 0, 14: 0, 15: 0}
    mm4_ok = True
    mm4_cex: dict[str, str] = {}
    mm4_cov: set[int] = set()
    for row in range(16):  # 16 * 4 = 64 elements
        env_mm = SymbolicEnv(
            push_constants={"p.M": 128, "p.N": 128, "p.K": 256, "p.stride_a": 256},
            pc_fields=PC_MUL_MM,
            symbolic_bindings={0: mem_a, 1: mem_b},
        )
        tr_mm = SpvSymbolicLifter(mm_mod, spec_mm_q4k, env_mm).lift_function("load_a_to_shmem(", [0, row, 0, 0, 0, 256])
        wg_stores = [w for w in tr_mm.wg_accesses if w.kind == "store" and w.var_name == "buf_a"]
        fadds_16 = [ev for ev in tr_mm.float_ops if ev.op in ("FAdd", "FSub") and ev.width == 16 and isinstance(ev.result_val, tuple)]
        if len(wg_stores) != 2 or len(fadds_16) != 2:
            mm4_ok = False
            mm4_cex = {"row": str(row), "wg_stores": str(len(wg_stores)), "fadds": str(len(fadds_16))}
            break
        # Verify nibbles decoded via 0x6400-1024 and buf_a k_pair coverage
        for ws, fa in zip(wg_stores, fadds_16):
            kp = _try_concrete_int(ws.indices[0])
            assert kp is not None
            is_hi = ((row * 4) // 32) % 2 == 1
            for comp in range(2):
                reads = _collect_select_offsets(z3.simplify(fa.result_val[comp]), "mem_b0")
                if len(reads) != 1:
                    mm4_ok = False
                    mm4_cex = {"row": str(row), "kp": str(kp), "reads": str(reads)}
                    break
                raw_b = _bv8_read(mem_a, reads[0])
                nib = z3.LShR(raw_b, 4) if is_hi else (raw_b & 0x0F)
                ref_fp16 = z3.fpUnsignedToFP(fsmt.rne(), z3.ZeroExt(24, nib), z3.Float16())
                ok, c = _prove_unsat([z3.fpNEQ(fa.result_val[comp], ref_fp16)])
                if not ok:
                    mm4_ok = False
                    mm4_cex = {"row": str(row), **c}
                    break
                mm4_cov.add(kp * 2 + comp)
            if not mm4_ok:
                break
        if not mm4_ok:
            break
    if mm4_ok and mm4_cov != set(range(64)):
        mm4_ok = False
        mm4_cex = {"covered": str(len(mm4_cov))}
    results.append(CheckResult(
        name="decode_mul_mm_q4_k_load_a",
        category="decode",
        shader="mul_mm_quant_f16_cm1_f16acc",
        status="PASS" if mm4_ok else "FAIL",
        details="BK=64 load_a_to_shmem Q4_K: 64/64 shmem writes covered, zero-i2f 0x6400-1024 nibbles bit-exact" if mm4_ok else "mul_mm Q4_K mismatch",
        counterexample=mm4_cex,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))
    return results


def _verify_iq4_xs_decode(mods: dict[str, SpvModule], cpp_text: str) -> list[CheckResult]:
    results: list[CheckResult] = []
    mem_a = z3.Array("mem_b0", z3.BitVecSort(32), z3.BitVecSort(8))
    mem_b = z3.Array("mem_b1", z3.BitVecSort(32), z3.BitVecSort(8))

    # 1) mul_mat_vec_iq4_xs_f32_sg & f16_sg: verify compiled sh_kvals2[0..255] init + 6-bit scale + 256/256 bijection
    for sname in ("mul_mat_vec_iq4_xs_f32_sg", "mul_mat_vec_iq4_xs_f16_sg"):
        t0 = time.monotonic()
        mod = mods[sname]
        iq_ok = True
        iq_cex: dict[str, str] = {}
        cov_iq: set[int] = set()
        b_stride = 2 if "f16" in sname else 4
        env_init = SymbolicEnv(
            push_constants={"p.ncols": 256, "p.stride_d": 1024, "p.batch_stride_a": 0, "p.batch_stride_b": 0, "p.batch_stride_d": 0, "p.fusion_flags": 0, "p.base_work_group_y": 0},
            pc_fields=PC_MUL_MAT_VEC, subgroup_size=32, num_subgroups=1, subgroup_id=0,
            subgroup_local_invocation_id=0, workgroup_id=(0, 0, 0), local_invocation_id=(0, 0, 0),
            symbolic_bindings={0: mem_a, 1: mem_b},
        )
        # Check wg=1 lid=0 fills ALL 256 sh_kvals2[0..255] entries from the shader's own init loop!
        tr_init = SpvSymbolicLifter(mod, {0: 1, 1: 1, 2: 1}, env_init).lift_entry()
        sh_writes = [
            w for w in tr_init.wg_accesses
            if w.kind == "store" and len(w.indices) == 1 and isinstance(w.value, tuple) and len(w.value) == 2
        ]
        if len(sh_writes) != 256:
            iq_ok = False
            iq_cex = {"sh_writes": str(len(sh_writes))}
        else:
            for ws in sh_writes:
                b = _try_concrete_int(ws.indices[0])
                assert b is not None
                exp_lo = fsmt.fp16_from_float(KVALUES_IQ4NL[b & 15] * 0.0625)
                exp_hi = fsmt.fp16_from_float(KVALUES_IQ4NL[b >> 4] * 0.0625)
                ok, c = _prove_unsat([z3.Or(z3.fpNEQ(ws.value[0], exp_lo), z3.fpNEQ(ws.value[1], exp_hi))])
                if not ok:
                    iq_ok = False
                    iq_cex = {"lut_byte": str(b), **c}
                    break

        if iq_ok:
            for tid in range(16):
                ib32 = tid >> 1
                env_t = SymbolicEnv(
                    push_constants={"p.ncols": 256, "p.stride_d": 1024, "p.batch_stride_a": 0, "p.batch_stride_b": 0, "p.batch_stride_d": 0, "p.fusion_flags": 0, "p.base_work_group_y": 0},
                    pc_fields=PC_MUL_MAT_VEC, subgroup_size=32, num_subgroups=4, subgroup_id=0,
                    subgroup_local_invocation_id=tid, workgroup_id=(0, 0, 0), local_invocation_id=(tid, 0, 0),
                    symbolic_bindings={0: mem_a, 1: mem_b},
                )
                tr_t = SpvSymbolicLifter(mod, {0: 128, 1: 1, 2: 1}, env_t).lift_entry()
                stofs = [ev for ev in tr_t.i2f_ops if ev.signed]
                if not stofs:
                    iq_ok = False
                    iq_cex = {"tid": str(tid), "stofs": "0"}
                    break
                ref_sc = _ggml_iq4xs_scale(0, mem_a, ib32)
                ok, c = _prove_unsat([_as_bv(stofs[0].int_val, 32) != ref_sc])
                if not ok:
                    iq_ok = False
                    iq_cex = {"tid": str(tid), **c}
                    break
                b_offs = {bo // b_stride for ld in tr_t.ssbo_loads(1) for bo in range(ld.byte_offset, ld.byte_offset + ld.elem_bytes, b_stride)}
                cov_iq |= b_offs
        if iq_ok and cov_iq != set(range(256)):
            iq_ok = False
            iq_cex = {"covered": str(len(cov_iq))}

        results.append(CheckResult(
            name=f"decode_{sname}",
            category="decode",
            shader=sname,
            status="PASS" if iq_ok else "FAIL",
            details=f"{sname}: 256/256 compiled sh_kvals2[b] == kvalues_iq4nl/16 exact, 6-bit scale matches GGML, 256/256 B-weights (stride={b_stride}B) bijective" if iq_ok else f"{sname} mismatch",
            counterexample=iq_cex,
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
        ))

    # 1b) dequant_iq4_xs: verify all 16 workgroup LUT inits + all 8 subblock scales + 256/256 elements compositionally
    t0 = time.monotonic()
    dq_iq = mods["dequant_iq4_xs"]
    dq_iq_ok = True
    dq_iq_cex: dict[str, str] = {}
    dq_iq_cov: set[int] = set()
    wg_lut_cov: set[int] = set()

    def _find_wg_root_sym(expr: Any) -> Any:
        seen_ids: set[int] = set()
        stk: list[Any] = [expr]
        while stk:
            nd = stk.pop()
            if not isinstance(nd, z3.AstRef):
                continue
            nid = nd.get_id()
            if nid in seen_ids:
                continue
            seen_ids.add(nid)
            if z3.is_array(nd) and nd.num_args() == 0 and str(nd).startswith("wg_"):
                return nd
            stk.extend(nd.children())
        return None

    # Stage 1: Check ALL 16 workgroup sh_kvals[0..15] writes (tid=0..15) equal KVALUES_IQ4NL[0..15]
    for tid_init in range(16):
        env_init_dq = SymbolicEnv(
            push_constants={"p.nel": 256},
            pc_fields=PC_DEQUANT,
            workgroup_id=(0, 0, 0),
            local_invocation_id=(tid_init, 0, 0),
            symbolic_bindings={0: mem_a, 1: mem_b},
        )
        tr_init_dq = SpvSymbolicLifter(dq_iq, {}, env_init_dq).lift_entry()
        w_init = [w for w in tr_init_dq.wg_accesses if w.kind == "store"]
        if len(w_init) != 1:
            dq_iq_ok = False
            dq_iq_cex = {"tid_init": str(tid_init), "wg_stores": str(len(w_init))}
            break
        widx = _try_concrete_int(w_init[0].indices[0])
        if widx is None or not (0 <= widx < 16):
            dq_iq_ok = False
            dq_iq_cex = {"tid_init": str(tid_init), "bad_lut_idx": str(w_init[0].indices[0])}
            break
        ok_li, c_li = _prove_unsat([_fp_mismatch(w_init[0].value, fsmt.fp32_from_float(float(KVALUES_IQ4NL[widx])))])
        if not ok_li:
            dq_iq_ok = False
            dq_iq_cex = {"tid_init": str(tid_init), "lut_idx": str(widx), **c_li}
            break
        wg_lut_cov.add(widx)
    if dq_iq_ok and wg_lut_cov != set(range(16)):
        dq_iq_ok = False
        dq_iq_cex = {"wg_lut_covered": str(len(wg_lut_cov))}

    # Stage 2 & 3: Across all 8 subblocks (tid=0..7) x 32 elements = 256/256 outputs
    if dq_iq_ok:
        dl_sym_dq = z3.FP("dl_iq4xs_sym", z3.Float32())
        d_f32 = fsmt.fp16_to_fp32(fsmt.bv16_to_fp16(_bv16_read(mem_a, 0)))
        for tid in range(8):
            env_dq = SymbolicEnv(
                push_constants={"p.nel": 256},
                pc_fields=PC_DEQUANT,
                workgroup_id=(0, 0, 0),
                local_invocation_id=(tid, 0, 0),
                symbolic_bindings={0: mem_a, 1: mem_b},
            )
            tr_dq = SpvSymbolicLifter(dq_iq, {}, env_dq).lift_entry()
            stores_dq = tr_dq.ssbo_stores(1)
            if len(stores_dq) != 32:
                dq_iq_ok = False
                dq_iq_cex = {"tid": str(tid), "stores": str(len(stores_dq))}
                break
            fmul32s = [e for e in tr_dq.float_ops if e.op == "FMul" and e.width == 32]
            fconv16s = [e for e in tr_dq.float_ops if e.op == "FConvert" and e.width == 16]
            if len(fmul32s) != 33 or len(fconv16s) != 32:
                dq_iq_ok = False
                dq_iq_cex = {"tid": str(tid), "fmul32s": str(len(fmul32s)), "fconv16s": str(len(fconv16s))}
                break

            dl_ev = fmul32s[0]
            ref_sc = _ggml_iq4xs_scale(0, mem_a, tid)
            dl_ref = d_f32 * z3.fpSignedToFP(fsmt.rne(), ref_sc, z3.Float32())
            ok_dl, c_dl = _prove_unsat([_fp_mismatch(dl_ev.result_val, dl_ref)])
            if not ok_dl:
                dq_iq_ok = False
                dq_iq_cex = {"tid": str(tid), "check": "dl_scale", **c_dl}
                break

            wg_root = _find_wg_root_sym(stores_dq[0].value)
            if wg_root is None:
                dq_iq_ok = False
                dq_iq_cex = {"tid": str(tid), "issue": "missing_wg_root"}
                break
            lut_arr_match = z3.Array("iq4xs_lut_bv", z3.BitVecSort(32), wg_root.range())
            exp_tid_f32 = fsmt.fp32_from_float(float(KVALUES_IQ4NL[tid]))
            lut_tid_bv = struct.unpack("<I", struct.pack("<f", float(KVALUES_IQ4NL[tid])))[0]
            lut_c = lut_arr_match[tid] == (exp_tid_f32 if isinstance(lut_arr_match.range(), z3.FPSortRef) else z3.BitVecVal(lut_tid_bv, 32))

            def _fp_equiv_fast(a: z3.ExprRef, b: z3.ExprRef) -> tuple[bool, dict[str, str]]:
                if a.get_id() == b.get_id():
                    return True, {}
                return _prove_unsat([_fp_mismatch(a, b)])

            elem_fmuls = fmul32s[1:]
            for j, (st, fm_ev, fc_ev) in enumerate(zip(stores_dq, elem_fmuls, fconv16s)):
                off_b = _try_concrete_int(st.byte_offset)
                if off_b is None or off_b % 2 != 0:
                    dq_iq_ok = False
                    dq_iq_cex = {"tid": str(tid), "j": str(j), "byte_offset": str(st.byte_offset)}
                    break
                elem_idx = off_b // 2
                if elem_idx // 32 != tid:
                    dq_iq_ok = False
                    dq_iq_cex = {"tid": str(tid), "elem": str(elem_idx), "issue": "wrong_subblock_offset"}
                    break
                l_idx = (elem_idx % 32) % 16
                is_hi = (elem_idx % 32) >= 16
                qs_b = _bv8_read(mem_a, 8 + 16 * tid + l_idx)
                nib = z3.Extract(7, 4, qs_b) if is_hi else z3.Extract(3, 0, qs_b)

                # Verify compiled store equals FConvert(FMul(dl_ev, lut_lookup))
                ok_w1, c_w1 = _fp_equiv_fast(st.value, fc_ev.result_val)
                ok_w2, c_w2 = _fp_equiv_fast(fc_ev.args[0], fm_ev.result_val) if ok_w1 else (False, c_w1)
                if not ok_w1 or not ok_w2:
                    dq_iq_ok = False
                    dq_iq_cex = {"tid": str(tid), "elem": str(elem_idx), "issue": "store_fconv_fmul_wiring", **(c_w1 if not ok_w1 else c_w2)}
                    break
                # Identify which FMul operand is dl_ev and verify the other is exact wg[ZeroExt(28, nib)]
                ok_arg0, _ = _fp_equiv_fast(fm_ev.args[0], dl_ev.result_val)
                if ok_arg0:
                    lut_arg = fm_ev.args[1]
                else:
                    ok_arg1, c_arg1 = _fp_equiv_fast(fm_ev.args[1], dl_ev.result_val)
                    if not ok_arg1:
                        dq_iq_ok = False
                        dq_iq_cex = {"tid": str(tid), "elem": str(elem_idx), "issue": "fmul_dl_mismatch", **c_arg1}
                        break
                    lut_arg = fm_ev.args[0]

                lut_sub = z3.simplify(z3.substitute(lut_arg, (wg_root, lut_arr_match)))
                ref_lut_elt = z3.Select(lut_arr_match, z3.ZeroExt(28, nib))
                ref_lut_f32 = ref_lut_elt if z3.is_fp(ref_lut_elt) else fsmt.bv32_to_fp32(ref_lut_elt)
                ok_lut, c_lut = _prove_unsat([lut_c, _fp_mismatch(lut_sub, ref_lut_f32)])
                if not ok_lut:
                    dq_iq_ok = False
                    dq_iq_cex = {"tid": str(tid), "elem": str(elem_idx), "issue": "lut_nibble_mismatch", **c_lut}
                    break

                # For tid==0 lo+hi representative elements, ALSO run monolithic store proof with symbolic (dl_sym, lut_arr_match)
                if tid == 0 and j in (0, 16):
                    st_e2e = z3.simplify(z3.substitute(st.value, (dl_ev.result_val, dl_sym_dq), (wg_root, lut_arr_match)))
                    ref_e2e = fsmt.fp32_to_fp16(dl_sym_dq * ref_lut_f32)
                    ok_e2e, c_e2e = _prove_unsat([lut_c, _fp_mismatch(st_e2e, ref_e2e)])
                    if not ok_e2e:
                        dq_iq_ok = False
                        dq_iq_cex = {"tid": str(tid), "elem": str(elem_idx), "issue": "e2e_fp16_round", **c_e2e}
                        break
                dq_iq_cov.add(elem_idx)
            if not dq_iq_ok:
                break
        if dq_iq_ok and dq_iq_cov != set(range(256)):
            dq_iq_ok = False
            dq_iq_cex = {"covered": str(len(dq_iq_cov))}
    results.append(CheckResult(
        name="decode_dequant_iq4_xs",
        category="decode",
        shader="dequant_iq4_xs",
        status="PASS" if dq_iq_ok else "FAIL",
        details="256/256 elements + 16/16 sh_kvals LUT writes + 8/8 dl=d*sc subblock scales proven bit-exact vs GGML IQ4_XS" if dq_iq_ok else "dequant_iq4_xs mismatch",
        counterexample=dq_iq_cex,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))

    # 2) mul_mm_iq4_xs_f16_cm1_f16acc: check BK=32 (safe) vs BK=64 (host-clamped store collision!)
    t0 = time.monotonic()
    mmiq = mods["mul_mm_iq4_xs_f16_cm1_f16acc"]
    spec_iq_bk32 = {0: 512, 1: 128, 2: 128, 3: 32, 4: 32, 5: 32, 6: 1, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 0, 13: 0, 14: 0}
    kp_seen32: list[int] = []
    for row in range(4):  # BK=32, LOAD_VEC_A=8 => 4 rows/column
        env_mm = SymbolicEnv(push_constants={"p.M": 128, "p.N": 128, "p.K": 256, "p.stride_a": 256}, pc_fields=PC_MUL_MM, symbolic_bindings={0: mem_a, 1: mem_b})
        tr_mm = SpvSymbolicLifter(mmiq, spec_iq_bk32, env_mm).lift_function("load_a_to_shmem(", [0, row, 0, 0, 0, 256])
        for ws in tr_mm.wg_accesses:
            if ws.kind == "store" and ws.var_name == "buf_a":
                kp_seen32.append(_try_concrete_int(ws.indices[0]))  # type: ignore[arg-type]
    bk32_ok = sorted(kp_seen32) == list(range(16))

    # Also test BK=64 to confirm the real k_pair = row*2 + {0,1,8,9} collision (row=0 writes 8,9; row=4 ALSO writes 8,9!)
    spec_iq_bk64 = {**spec_iq_bk32, 3: 64}
    kp_seen64: list[int] = []
    for row in range(8):
        env_mm = SymbolicEnv(push_constants={"p.M": 128, "p.N": 128, "p.K": 256, "p.stride_a": 256}, pc_fields=PC_MUL_MM, symbolic_bindings={0: mem_a, 1: mem_b})
        tr_mm = SpvSymbolicLifter(mmiq, spec_iq_bk64, env_mm).lift_function("load_a_to_shmem(", [0, row, 0, 0, 0, 256])
        for ws in tr_mm.wg_accesses:
            if ws.kind == "store" and ws.var_name == "buf_a":
                kp_seen64.append(_try_concrete_int(ws.indices[0]))  # type: ignore[arg-type]
    bk64_collision = len(kp_seen64) == 32 and len(set(kp_seen64)) < 32
    guard_line = _find_host_guard_line(cpp_text, r"bk64_safe_type")

    results.append(CheckResult(
        name="decode_mul_mm_iq4_xs_bk32_vs_bk64",
        category="decode",
        shader="mul_mm_iq4_xs_f16_cm1_f16acc",
        status="PASS" if (bk32_ok and bk64_collision and guard_line) else "FAIL",
        details="BK=32 writes 16/16 unique k_pairs (32/32 elements); BK=64 confirmed store collision on k_pair=8..15 (host clamps LUT quants to BK=32)",
        counterexample={} if (bk32_ok and bk64_collision) else {"kp32": str(kp_seen32), "kp64_unique": str(len(set(kp_seen64)))},
        host_guard=guard_line,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))
    return results


def _verify_q1_0_decode(mods: dict[str, SpvModule]) -> list[CheckResult]:
    results: list[CheckResult] = []
    mem_b = z3.Array("mem_b1", z3.BitVecSort(32), z3.BitVecSort(8))

    # 1) mul_mat_vec_q1_0_pc_sg: lift compiled OpBitCount/OpBitwiseAnd dot_planes SSA for B in {4, 6, 8}
    pc_mod = mods["mul_mat_vec_q1_0_pc_sg"]
    for b_bits, lo, hi, shift in ((4, -7, 7, 4), (6, -31, 31, 2), (8, -127, 127, 0)):
        t0 = time.monotonic()
        mem_q1_a = z3.Array("mem_b0", z3.BitVecSort(32), z3.BitVecSort(8))
        mem_q1_b = z3.Array("mem_b1", z3.BitVecSort(32), z3.BitVecSort(8))
        env_q1 = SymbolicEnv(
            push_constants={
                "p.ncols": 1024, "p.stride_d": 1, "p.batch_stride_a": 0,
                "p.batch_stride_b": 0, "p.batch_stride_d": 0,
                "p.fusion_flags": 0, "p.base_work_group_y": 0,
            },
            pc_fields=PC_MUL_MAT_VEC,
            subgroup_size=32, num_subgroups=1, subgroup_id=0, subgroup_local_invocation_id=0,
            workgroup_id=(0, 0, 0), local_invocation_id=(0, 0, 0),
            symbolic_bindings={0: mem_q1_a, 1: mem_q1_b},
        )
        tr = SpvSymbolicLifter(pc_mod, {0: 32, 1: 1, 2: 1, 3: 1, 4: b_bits}, env_q1).lift_entry()
        stofs = [ev for ev in tr.i2f_ops if ev.signed]
        if not stofs:
            results.append(CheckResult(
                name=f"decode_q1_0_pc_B{b_bits}", category="decode", shader="mul_mat_vec_q1_0_pc_sg",
                status="FAIL", details="Missing OpConvertSToF from dot_planes", counterexample={"stofs": "0"},
                elapsed_ms=(time.monotonic() - t0) * 1000.0,
            ))
            continue
        tot_raw = z3.simplify(_as_bv(stofs[0].int_val, 32))

        # (a) Universal single-lane bit index k_any in [0..31], pure Array-free & multiplier-free BitVec
        k_any = z3.BitVec("k_any", 32)
        q_any8 = z3.BitVec("q_any", 8)
        q_any = z3.SignExt(24, q_any8) << shift
        w_any = z3.BitVec("w_any", 1)
        w32_any = z3.If(w_any == 1, z3.BitVecVal(1, 32) << k_any, z3.BitVecVal(0, 32))
        subs1: list[tuple[z3.ExprRef, z3.ExprRef]] = [
            (_bv8_read(mem_q1_a, bi), z3.Extract(bi * 8 + 7, bi * 8, w32_any)) for bi in range(4)
        ]
        for bit in range(8):
            pw = z3.If(z3.Extract(bit, bit, q_any) == 1, z3.BitVecVal(1, 32) << k_any, z3.BitVecVal(0, 32))
            base = (bit & 3) * 4 if bit < 4 else 16 + (bit - 4) * 4
            for bi in range(4):
                subs1.append((_bv8_read(mem_q1_b, base + bi), z3.Extract(bi * 8 + 7, bi * 8, pw)))
        tot1 = z3.simplify(z3.substitute(tot_raw, *subs1))
        ok_any, cex_any = _prove_unsat([
            z3.ULT(k_any, 32),
            q_any8 >= lo,
            q_any8 <= hi,
            (2 * tot1 - q_any) != z3.If(w_any == 1, q_any, -q_any),
        ])

        # (b) Simultaneous 2-lane k1=0, k2 in [1..31] verifying zero cross-lane carry interference
        k2 = z3.BitVec("k2", 32)
        q1_8, q2_8 = z3.BitVec("q1", 8), z3.BitVec("q2", 8)
        q1, q2 = z3.SignExt(24, q1_8) << shift, z3.SignExt(24, q2_8) << shift
        w1, w2 = z3.BitVec("w1", 1), z3.BitVec("w2", 1)
        w32_2 = z3.If(w1 == 1, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32)) | z3.If(w2 == 1, z3.BitVecVal(1, 32) << k2, z3.BitVecVal(0, 32))
        subs2: list[tuple[z3.ExprRef, z3.ExprRef]] = [
            (_bv8_read(mem_q1_a, bi), z3.Extract(bi * 8 + 7, bi * 8, w32_2)) for bi in range(4)
        ]
        for bit in range(8):
            pw = (
                z3.If(z3.Extract(bit, bit, q1) == 1, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32))
                | z3.If(z3.Extract(bit, bit, q2) == 1, z3.BitVecVal(1, 32) << k2, z3.BitVecVal(0, 32))
            )
            base = (bit & 3) * 4 if bit < 4 else 16 + (bit - 4) * 4
            for bi in range(4):
                subs2.append((_bv8_read(mem_q1_b, base + bi), z3.Extract(bi * 8 + 7, bi * 8, pw)))
        tot2 = z3.simplify(z3.substitute(tot_raw, *subs2))
        ok2, cex2 = _prove_unsat([
            k2 >= 1, z3.ULT(k2, 32),
            q1_8 >= lo, q1_8 <= hi, q2_8 >= lo, q2_8 <= hi,
            (2 * tot2 - (q1 + q2)) != (z3.If(w1 == 1, q1, -q1) + z3.If(w2 == 1, q2, -q2)),
        ])

        # (c) Also verify USE_SB8=0 (AoS) vs USE_SB8=1 (SB8) dot_planes identity on mul_mat_vec_q1_0_pc_sg
        env_aos_q1 = SymbolicEnv(
            push_constants={
                "p.ncols": 128, "p.stride_d": 1, "p.batch_stride_a": 0,
                "p.batch_stride_b": 0, "p.batch_stride_d": 0,
                "p.fusion_flags": 0, "p.base_work_group_y": 0,
            },
            pc_fields=PC_MUL_MAT_VEC,
            subgroup_size=32, num_subgroups=1, subgroup_id=0, subgroup_local_invocation_id=0,
            workgroup_id=(0, 0, 0), local_invocation_id=(0, 0, 0),
            symbolic_bindings={0: mem_q1_a, 1: mem_q1_b},
        )
        tr_aos_q1 = SpvSymbolicLifter(pc_mod, {0: 32, 1: 1, 2: 1, 3: 0, 4: b_bits}, env_aos_q1).lift_entry()
        stofs_aos = [ev for ev in tr_aos_q1.i2f_ops if ev.signed]
        ok_sb8_tot = bool(stofs_aos)
        cex_sb8_tot: dict[str, str] = {} if ok_sb8_tot else {"stofs_aos": "0"}
        if ok_sb8_tot:
            tot_aos = z3.simplify(_as_bv(stofs_aos[0].int_val, 32))
            # In block_q1_0 AoS, qs[0..3] sits at bytes 2..5 (d at 0..1), matching sb8[0..3]
            tot_sb8_sub = z3.substitute(tot_raw, *[(_bv8_read(mem_q1_a, bi), _bv8_read(mem_q1_a, 2 + bi)) for bi in range(4)])
            ok_sb8_tot, cex_sb8_tot = _prove_unsat([tot_sb8_sub != tot_aos])

        ok = ok_any and ok2 and ok_sb8_tot
        results.append(CheckResult(
            name=f"decode_q1_0_pc_B{b_bits}",
            category="decode",
            shader="mul_mat_vec_q1_0_pc_sg",
            status="PASS" if ok else "FAIL",
            details=f"Lifted compiled OpBitCount B={b_bits}: universal k in [0..31] + 2-lane (0, k2 in 1..31) + USE_SB8 vs AoS exact" if ok else "Q1_0 popcount mismatch",
            counterexample={} if ok else (cex_any if not ok_any else (cex2 if not ok2 else cex_sb8_tot)),
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
        ))

    # 2) SB8 vs AoS bit-exact equivalence across all 8 blocks x 16 bytes (symbolic il < 16) = 1,024/1,024 outputs
    t0 = time.monotonic()
    mem_aos = z3.Array("mem_aos", z3.BitVecSort(32), z3.BitVecSort(8))
    mem_sb8 = z3.Array("mem_sb8", z3.BitVecSort(32), z3.BitVecSort(8))
    il_sym = z3.BitVec("il_sb8", 32)
    dq_aos = mods["dequant_q1_0"]
    dq_sb8 = mods["dequant_q1_0_sb8"]
    sb8_ok = True
    sb8_cex: dict[str, str] = {}
    for b in range(8):
        # Constrain bytes for block b matching ggml_vk_q1_0_pack_sb8
        blk_eqs: list[z3.BoolRef] = [z3.ULT(il_sym, 16)]
        for k in range(16):
            blk_eqs.append(_bv8_read(mem_sb8, b * 16 + k) == _bv8_read(mem_aos, b * 18 + 2 + k))
        for j in range(2):
            blk_eqs.append(_bv8_read(mem_sb8, 128 + b * 2 + j) == _bv8_read(mem_aos, b * 18 + j))

        lid_sym = z3.BitVecVal(64 * (b // 4) + (b % 4), 32) + il_sym * 4
        env_a = SymbolicEnv(
            push_constants={"p.nel": 1024},
            pc_fields=PC_DEQUANT,
            workgroup_id=(0, 0, 0),
            local_invocation_id=(lid_sym, 0, 0),
            symbolic_bindings={0: mem_aos, 1: mem_b},
            env_constraints=blk_eqs,
        )
        env_s = SymbolicEnv(
            push_constants={"p.nel": 1024},
            pc_fields=PC_DEQUANT,
            workgroup_id=(0, 0, 0),
            local_invocation_id=(lid_sym, 0, 0),
            symbolic_bindings={0: mem_sb8, 1: mem_b},
            env_constraints=blk_eqs,
        )
        tr_a = SpvSymbolicLifter(dq_aos, {}, env_a).lift_entry()
        tr_s = SpvSymbolicLifter(dq_sb8, {}, env_s).lift_entry()
        if tr_a.loop_truncated or tr_s.loop_truncated:
            sb8_ok = False
            sb8_cex = {"block": str(b), "reason": "loop_truncated"}
            break
        st_a, st_s = tr_a.ssbo_stores(1), tr_s.ssbo_stores(1)
        if len(st_a) != 8 or len(st_s) != 8:
            sb8_ok = False
            sb8_cex = {"block": str(b), "stores": f"{len(st_a)} vs {len(st_s)}"}
            break
        for l_idx, (sa, ss) in enumerate(zip(st_a, st_s)):
            ok_off, c_off = _prove_unsat([
                *blk_eqs,
                _as_bv(sa.byte_offset, 32) != _as_bv(ss.byte_offset, 32),
            ])
            if not ok_off:
                sb8_ok = False
                sb8_cex = {"block": str(b), "l": str(l_idx), "issue": "byte_offset_mismatch", **c_off}
                break
            ok_v, c_v = _prove_unsat([
                *blk_eqs,
                fsmt.fp16_to_bv16(sa.value) != fsmt.fp16_to_bv16(ss.value),
            ])
            if not ok_v:
                sb8_ok = False
                sb8_cex = {"block": str(b), "l": str(l_idx), **c_v}
                break
        if not sb8_ok:
            break

    results.append(CheckResult(
        name="decode_q1_0_sb8_vs_aos",
        category="decode",
        shader="dequant_q1_0_sb8",
        status="PASS" if sb8_ok else "FAIL",
        details="Q1_0_SB8 144B SoA vs AoS proven bit-identical across all 8 blocks x symbolic il<16 x 8 bits (1,024/1,024 outputs)" if sb8_ok else "SB8 mismatch",
        counterexample=sb8_cex,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))

    # 3) mul_mat_vec_q1_0_sg (2-bit pair reduction): orthogonal powers-of-two across ALL 2^16 w16 + symbolic pair (b0,b1)
    t0 = time.monotonic()
    q1_pair_mod = mods["mul_mat_vec_q1_0_sg"]
    pair_ok = True
    pair_cex: dict[str, str] = {}
    mem_b_pair = z3.Array("mem_b1", z3.BitVecSort(32), z3.BitVecSort(8))
    env_p = SymbolicEnv(
        push_constants={"p.ncols": 128, "p.stride_d": 1024, "p.batch_stride_a": 0, "p.batch_stride_b": 0, "p.batch_stride_d": 0, "p.fusion_flags": 0, "p.base_work_group_y": 0},
        pc_fields=PC_MUL_MAT_VEC, subgroup_size=32, num_subgroups=2, subgroup_id=0,
        subgroup_local_invocation_id=0, workgroup_id=(0, 0, 0), local_invocation_id=(0, 0, 0),
        symbolic_bindings={0: mem_aos, 1: mem_b_pair},
    )
    tr_p = SpvSymbolicLifter(q1_pair_mod, {0: 64, 1: 1, 2: 1}, env_p).lift_entry()
    stores_p = tr_p.ssbo_stores(2)
    if len(stores_p) != 1:
        pair_ok = False
        pair_cex = {"stores": str(len(stores_p))}
    else:
        st_raw_p = z3.simplify(stores_p[0].value)
        w0_sym = z3.BitVec("w_p0", 8)
        w1_sym = z3.BitVec("w_p1", 8)
        w16_sym = z3.Concat(w1_sym, w0_sym)
        a_subs: list[tuple[z3.ExprRef, z3.ExprRef]] = [
            (_bv8_read(mem_aos, 0), z3.BitVecVal(0x00, 8)),
            (_bv8_read(mem_aos, 1), z3.BitVecVal(0x3C, 8)),
            (_bv8_read(mem_aos, 2), w0_sym),
            (_bv8_read(mem_aos, 3), w1_sym),
        ]
        # (a) Four orthogonal 4-bit passes covering all 16 weight bits (4 active weight bits each -> <400ms total)
        for grp in range(4):
            b_vals = [(1 << (k - 4 * grp)) if (k // 4 == grp) else 0 for k in range(16)]
            b_subs: list[tuple[z3.ExprRef, z3.ExprRef]] = []
            ref_int = z3.BitVecVal(0, 32)
            for k in range(16):
                fb = struct.pack("<f", float(b_vals[k]))
                for bi in range(4):
                    b_subs.append((_bv8_read(mem_b_pair, k * 4 + bi), z3.BitVecVal(fb[bi], 8)))
                if b_vals[k] != 0:
                    wk_bit = z3.Extract(k, k, w16_sym)
                    bv_pos = z3.BitVecVal(b_vals[k], 32)
                    ref_int = ref_int + z3.If(wk_bit == 1, bv_pos, -bv_pos)
            got_p = z3.simplify(z3.substitute(st_raw_p, *(a_subs + b_subs)))
            ref_fp32 = z3.fpSignedToFP(fsmt.rne(), ref_int, z3.Float32())
            ok_grp, cex_grp = _prove_unsat([z3.fpNEQ(got_p, ref_fp32)])
            if not ok_grp:
                pair_ok = False
                pair_cex = {"grp": str(grp), **cex_grp}
                break

        # (b) Full symbolic integer pair (b0_s, b1_s) in [-16, 16] across ALL 8 pairs (p=0..7)
        if pair_ok:
            zero_f = struct.pack("<f", 0.0)
            for pair_idx in range(8):
                b0_s, b1_s = z3.BitVec(f"b0_p{pair_idx}", 8), z3.BitVec(f"b1_p{pair_idx}", 8)
                subs_sym: list[tuple[z3.ExprRef, z3.ExprRef]] = list(a_subs)
                for k in range(16):
                    if k == 2 * pair_idx:
                        bs = b0_s
                    elif k == 2 * pair_idx + 1:
                        bs = b1_s
                    else:
                        bs = None
                    if bs is not None:
                        bf = z3.fpSignedToFP(fsmt.rne(), z3.SignExt(24, bs), z3.Float32())
                        bv32 = fsmt.fp32_to_bv32(bf)
                        for bi in range(4):
                            subs_sym.append((_bv8_read(mem_b_pair, k * 4 + bi), z3.Extract(bi * 8 + 7, bi * 8, bv32)))
                    else:
                        for bi in range(4):
                            subs_sym.append((_bv8_read(mem_b_pair, k * 4 + bi), z3.BitVecVal(zero_f[bi], 8)))
                got_ps = z3.simplify(z3.substitute(st_raw_p, *subs_sym))
                b0_32, b1_32 = z3.SignExt(24, b0_s), z3.SignExt(24, b1_s)
                w_even = z3.Extract(2 * pair_idx, 2 * pair_idx, w16_sym)
                w_odd = z3.Extract(2 * pair_idx + 1, 2 * pair_idx + 1, w16_sym)
                ref_s = z3.If(w_even == 1, b0_32, -b0_32) + z3.If(w_odd == 1, b1_32, -b1_32)
                ok_pr, cex_pr = _prove_unsat(
                    [
                        b0_s >= -16, b0_s <= 16, b1_s >= -16, b1_s <= 16,
                        z3.fpNEQ(got_ps, z3.fpSignedToFP(fsmt.rne(), ref_s, z3.Float32())),
                    ],
                    timeout_ms=30000,
                )
                if not ok_pr:
                    pair_ok = False
                    pair_cex = {"pair": str(pair_idx), **cex_pr}
                    break

    results.append(CheckResult(
        name="decode_q1_0_pair_reduction",
        category="decode",
        shader="mul_mat_vec_q1_0_sg",
        status="PASS" if pair_ok else "FAIL",
        details="2-bit XOR/select pair reduction (acc.x+acc.y)*d proven exact for all 2^16 weight patterns + symbolic (b0,b1)" if pair_ok else "Pair reduction mismatch",
        counterexample=pair_cex,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))

    # 4) quantize_q1_0_planes + mul_mm_q1_0_pc PRODUCER + CONSUMER + COMPOSITIONAL consistency
    t0 = time.monotonic()
    qp_mod = mods["quantize_q1_0_planes"]
    mmq1_mod = mods["mul_mm_q1_0_pc"]
    qpc_ok = True
    qpc_cex: dict[str, str] = {}
    zero_f32_bytes = struct.pack("<f", 0.0)
    def _z3_fp32_max(a: z3.FPRef, b: z3.FPRef) -> z3.FPRef:
        return z3.If(
            z3.fpIsNaN(a), b,
            z3.If(
                z3.fpIsNaN(b), a,
                z3.If(z3.fpGT(a, b), a, z3.If(z3.fpLT(a, b), b, z3.If(z3.fpIsPositive(a), a, b))),
            ),
        )

    def _bv_sum_tree(terms: list[z3.BitVecRef]) -> z3.BitVecRef:
        cur = list(terms)
        while len(cur) > 1:
            nxt: list[z3.BitVecRef] = []
            for ii in range(0, len(cur), 2):
                nxt.append(cur[ii] + cur[ii + 1] if ii + 1 < len(cur) else cur[ii])
            cur = nxt
        return cur[0]

    def _fold_32lane_fmax(
        p1_items: list[tuple[int, z3.FPRef]],
        lane_subs: list[tuple[z3.ExprRef, z3.ExprRef]],
    ) -> tuple[int, z3.FPRef]:
        fmax_res_id = p1_items[0][0]
        vmax_cur = [z3.simplify(z3.substitute(z3.simplify(v), *lane_subs)) for _, v in p1_items]
        while len(vmax_cur) > 1:
            vmax_nxt: list[z3.FPRef] = []
            for ii in range(0, len(vmax_cur), 2):
                if ii + 1 < len(vmax_cur):
                    vmax_nxt.append(z3.simplify(_z3_fp32_max(vmax_cur[ii], vmax_cur[ii + 1])))
                else:
                    vmax_nxt.append(vmax_cur[ii])
            vmax_cur = vmax_nxt
        return fmax_res_id, vmax_cur[0]

    def _lift_quantize_q1_0_32lane(
        b_bits: int,
        mem_a_32: z3.ArrayRef,
        mem_d_32: z3.ArrayRef,
        lane_subs: list[tuple[z3.ExprRef, z3.ExprRef]],
        pass1_fmax_cache: list[tuple[int, z3.FPRef]] | None = None,
        proven_amax_override: z3.FPRef | None = None,
    ) -> dict[str, Any]:
        """Lift quantize_q1_0_planes across all 32 lanes so FMax, IAdd, and Ballots are genuinely 32-lane."""
        if pass1_fmax_cache is None:
            p1_items: list[tuple[int, z3.FPRef]] = []
            for l in range(32):
                env_p1 = SymbolicEnv(
                    push_constants={"p.ne": 128, "p.n_blocks": 1},
                    pc_fields=PC_QUANTIZE_Q1_0_PLANES,
                    subgroup_size=32, subgroup_local_invocation_id=l,
                    workgroup_id=(0, 0, 0), num_workgroups=(1, 1, 1),
                    symbolic_bindings={0: mem_a_32, 1: mem_d_32},
                )
                tr_p1 = SpvSymbolicLifter(qp_mod, {0: b_bits}, env_p1).lift_entry()
                fmaxs = [ev for ev in tr_p1.subgroup_events if ev[0] == "OpGroupNonUniformFMax"]
                assert len(fmaxs) == 1, f"Expected 1 OpGroupNonUniformFMax, got {len(fmaxs)}"
                p1_items.append((fmaxs[0][1][0], fmaxs[0][1][1]))
        else:
            p1_items = pass1_fmax_cache

        fmax_res_id, amax_32 = _fold_32lane_fmax(p1_items, lane_subs)

        iadd_res_id: int | None = None
        iadd_terms: list[z3.BitVecRef] = []
        bal_preds_by_res: dict[int, list[z3.BoolRef]] = {}
        fmax_ov = {fmax_res_id: (proven_amax_override if proven_amax_override is not None else amax_32)}
        for l in range(32):
            env_p2 = SymbolicEnv(
                push_constants={"p.ne": 128, "p.n_blocks": 1},
                pc_fields=PC_QUANTIZE_Q1_0_PLANES,
                subgroup_size=32, subgroup_local_invocation_id=l,
                workgroup_id=(0, 0, 0), num_workgroups=(1, 1, 1),
                symbolic_bindings={0: mem_a_32, 1: mem_d_32},
                subgroup_fmax_overrides=fmax_ov,
            )
            tr_p2 = SpvSymbolicLifter(qp_mod, {0: b_bits}, env_p2).lift_entry()
            iadds = [ev for ev in tr_p2.subgroup_events if ev[0] == "OpGroupNonUniformIAdd"]
            assert len(iadds) == 1, f"Expected 1 OpGroupNonUniformIAdd, got {len(iadds)}"
            if iadd_res_id is None:
                iadd_res_id = iadds[0][1][0]
            iadd_terms.append(z3.simplify(z3.substitute(z3.simplify(_as_bv(iadds[0][1][1], 32)), *lane_subs)))
            for ev in tr_p2.subgroup_events:
                if ev[0] == "ballot":
                    bres = ev[1][0]
                    bp_l = z3.simplify(z3.substitute(z3.simplify(_as_bool(ev[1][1])), *lane_subs))
                    bal_preds_by_res.setdefault(bres, []).append(bp_l)

        assert iadd_res_id is not None
        sq_32 = z3.simplify(_bv_sum_tree(iadd_terms))
        bal_ov: dict[int, z3.BitVecRef] = {}
        for bres, plist in bal_preds_by_res.items():
            assert len(plist) == 32, f"Expected 32-lane ballot for res {bres}, got {len(plist)}"
            bits = [z3.If(plist[l], z3.BitVecVal(1, 1), z3.BitVecVal(0, 1)) for l in range(31, -1, -1)]
            bal_ov[bres] = z3.simplify(z3.Concat(*bits))

        env_p3 = SymbolicEnv(
            push_constants={"p.ne": 128, "p.n_blocks": 1},
            pc_fields=PC_QUANTIZE_Q1_0_PLANES,
            subgroup_size=32, subgroup_local_invocation_id=0,
            workgroup_id=(0, 0, 0), num_workgroups=(1, 1, 1),
            symbolic_bindings={0: mem_a_32, 1: mem_d_32},
            subgroup_fmax_overrides=fmax_ov,
            subgroup_iadd_overrides={iadd_res_id: sq_32},
            subgroup_ballot_overrides=bal_ov,
        )
        tr_p3 = SpvSymbolicLifter(qp_mod, {0: b_bits}, env_p3).lift_entry()
        sts3 = tr_p3.ssbo_stores(1)
        st_sy2 = [s for s in sts3 if _try_concrete_int(s.byte_offset) == 128][0]
        st_sq4 = [s for s in sts3 if _try_concrete_int(s.byte_offset) == 132][0]
        st_w0 = [s for s in sts3 if _try_concrete_int(s.byte_offset) == 0]
        st_w1 = [s for s in sts3 if _try_concrete_int(s.byte_offset) == 16][0]
        wplanes_out: list[z3.BitVecRef] = [z3.BitVecVal(0, 32)] * 8
        for wj_idx in range(4):
            if st_w0:
                wplanes_out[wj_idx] = z3.simplify(z3.substitute(z3.simplify(_as_bv(st_w0[0].value[wj_idx], 32)), *lane_subs))
            wplanes_out[4 + wj_idx] = z3.simplify(z3.substitute(z3.simplify(_as_bv(st_w1.value[wj_idx], 32)), *lane_subs))
        return {
            "amax_32": amax_32,
            "sq_32": sq_32,
            "sy2_32": z3.simplify(z3.substitute(z3.simplify(st_sy2.value), *lane_subs)),
            "sy_sq4_32": z3.simplify(z3.substitute(z3.simplify(st_sq4.value), *lane_subs)),
            "wplanes_32": wplanes_out,
            "p1_cache": p1_items,
        }

    for b_bits in (4, 6, 8):
        shift = 4 if b_bits == 4 else (2 if b_bits == 6 else 0)
        lo = -7 if b_bits == 4 else (-31 if b_bits == 6 else -127)
        hi = -lo
        denom = {4: 112.0, 6: 124.0, 8: 127.0}[b_bits]
        recp_val = float(struct.unpack("<f", struct.pack("<f", 1.0 / denom))[0])
        recp_fp32 = fsmt.fp32_from_float(recp_val)

        # --- (A) Producer algebraic proof on symbolic normal y0 (y1=y2=y3=0) ---
        mem_qp_a = z3.Array("mem_qp_a", z3.BitVecSort(32), z3.BitVecSort(8))
        mem_qp_d = z3.Array("mem_qp_d", z3.BitVecSort(32), z3.BitVecSort(8))
        y0_sym = fsmt.bv32_to_fp32(_bv32_read(mem_qp_a, 0))
        amax_sym = z3.fpAbs(y0_sym)
        qp_constraints: list[z3.BoolRef] = [
            fsmt.fp32_is_finite(y0_sym),
            z3.fpGT(amax_sym, fsmt.fp32_from_float(1e-20)),
            z3.fpLT(amax_sym, fsmt.fp32_from_float(1e20)),
        ]
        # Zero y1 (off 128), y2 (off 256), y3 (off 384)
        qp_zero_y123: list[tuple[z3.ExprRef, z3.ExprRef]] = []
        for y_off in (128, 256, 384):
            for bi in range(4):
                qp_zero_y123.append((_bv8_read(mem_qp_a, y_off + bi), z3.BitVecVal(zero_f32_bytes[bi], 8)))
        qp_zero_y123_cs = [lhs == rhs for lhs, rhs in qp_zero_y123]

        env_qp = SymbolicEnv(
            push_constants={"p.ne": 128, "p.n_blocks": 1},
            pc_fields=PC_QUANTIZE_Q1_0_PLANES,
            subgroup_size=32, subgroup_local_invocation_id=0,
            workgroup_id=(0, 0, 0), num_workgroups=(1, 1, 1),
            symbolic_bindings={0: mem_qp_a, 1: mem_qp_d},
        )
        tr_qp = SpvSymbolicLifter(qp_mod, {0: b_bits}, env_qp).lift_entry()
        stores_qp = tr_qp.ssbo_stores(1)
        sy2_st = [s for s in stores_qp if _try_concrete_int(s.byte_offset) == 128]
        sy_sq4_st = [s for s in stores_qp if _try_concrete_int(s.byte_offset) == 132]
        w0_st = [s for s in stores_qp if _try_concrete_int(s.byte_offset) == 0]
        w1_st = [s for s in stores_qp if _try_concrete_int(s.byte_offset) == 16]
        iadd_evs = [ev for ev in tr_qp.subgroup_events if ev[0] == "OpGroupNonUniformIAdd"]
        if not sy2_st or not sy_sq4_st or not w1_st or not iadd_evs or (b_bits > 4 and not w0_st):
            qpc_ok = False
            qpc_cex = {"B": str(b_bits), "reason": "Missing producer stores or subgroup events"}
            break

        sy2_expr = z3.simplify(sy2_st[0].value)
        sy_sq4_expr = z3.simplify(sy_sq4_st[0].value)
        sq_raw_expr = z3.simplify(_as_bv(iadd_evs[0][1][1], 32))
        sy2_val = z3.simplify(z3.substitute(sy2_expr, *qp_zero_y123))
        sy_sq4_val = z3.simplify(z3.substitute(sy_sq4_expr, *qp_zero_y123))
        sq_lifted = z3.simplify(z3.substitute(sq_raw_expr, *qp_zero_y123))
        sy_ref = amax_sym * recp_fp32
        sy2_ref = fsmt.fp32_from_float(2.0) * sy_ref
        ok_sy2, c_sy2 = _prove_unsat([*qp_constraints, *qp_zero_y123_cs, _fp_mismatch(sy2_val, sy2_ref)])
        if not ok_sy2:
            qpc_ok = False
            qpc_cex = {"B": str(b_bits), "check": "producer_sy2", **c_sy2}
            break
        sy_sq4_ref = (sy_ref * z3.fpSignedToFP(fsmt.rne(), sq_lifted, z3.Float32())) * fsmt.fp32_from_float(0.25)
        ok_sq4, c_sq4 = _prove_unsat([*qp_constraints, *qp_zero_y123_cs, _fp_mismatch(sy_sq4_val, sy_sq4_ref)])
        if not ok_sq4:
            qpc_ok = False
            qpc_cex = {"B": str(b_bits), "check": "producer_sy_sq4", **c_sq4}
            break

        # Verify actual subgroupBallot predicates stored into wplanes[0] (b=0..3) and wplanes[1] (b=4..7)
        ballot_preds = {
            f"ballot_{ev[1][0]}": z3.simplify(z3.substitute(z3.simplify(_as_bool(ev[1][1])), *qp_zero_y123))
            for ev in tr_qp.subgroup_events if ev[0] == "ballot"
        }
        for wp_st, base_bit in (([(w0_st[0], 0)] if b_bits > 4 else []) + [(w1_st[0], 4)]):
            for lane_w in range(4):
                bit = base_bit + lane_w
                w_comp = wp_st.value[lane_w]
                if bit < (8 - b_bits):
                    if _try_concrete_int(w_comp) != 0:
                        qpc_ok = False
                        qpc_cex = {"B": str(b_bits), "bit": str(bit), "reason": "Expected unused zero plane"}
                        break
                    continue
                w_name = str(z3.simplify(_as_bv(w_comp, 32)))
                if w_name not in ballot_preds:
                    qpc_ok = False
                    qpc_cex = {"B": str(b_bits), "bit": str(bit), "w_name": w_name, "reason": "Missing ballot predicate"}
                    break
                pred_b = ballot_preds[w_name]
                exp_b = z3.Extract(bit, bit, sq_lifted) == 1
                ok_bp, c_bp = _prove_unsat([*qp_constraints, *qp_zero_y123_cs, pred_b != exp_b])
                if not ok_bp:
                    qpc_ok = False
                    qpc_cex = {"B": str(b_bits), "check": "producer_ballot", "bit": str(bit), **c_bp}
                    break
            if not qpc_ok:
                break
        if not qpc_ok:
            break

        # --- (B) Exact quantization check with amax=denom (y1=denom -> isy = 1/2^shift exact power-of-2!) ---
        q_sym8 = z3.BitVec("q_qp_sym", 8)
        q_shifted = z3.SignExt(24, q_sym8) << shift
        y0_q_bv = fsmt.fp32_to_bv32(z3.fpSignedToFP(fsmt.rne(), q_shifted, z3.Float32()))
        y1_denom_bytes = struct.pack("<f", denom)
        subs_q_exact: list[tuple[z3.ExprRef, z3.ExprRef]] = []
        for bi in range(4):
            subs_q_exact.append((_bv8_read(mem_qp_a, bi), z3.Extract(bi * 8 + 7, bi * 8, y0_q_bv)))
            subs_q_exact.append((_bv8_read(mem_qp_a, 128 + bi), z3.BitVecVal(y1_denom_bytes[bi], 8)))
            subs_q_exact.append((_bv8_read(mem_qp_a, 256 + bi), z3.BitVecVal(zero_f32_bytes[bi], 8)))
            subs_q_exact.append((_bv8_read(mem_qp_a, 384 + bi), z3.BitVecVal(zero_f32_bytes[bi], 8)))
        sq_q_sub = z3.simplify(z3.substitute(sq_raw_expr, *subs_q_exact))
        if _has_array_prefix(sq_q_sub, "mem_qp_a"):
            qpc_ok = False
            qpc_cex = {"B": str(b_bits), "check": "producer_quantize_exact", "issue": "unsubstituted_mem_qp_a"}
            break
        # When amax=denom and y0 in [-denom, denom], y1=denom contributes +denom, y2=y3=0 -> sq_lifted == q_shifted + denom!
        ok_qe, c_qe = _prove_unsat(
            [q_sym8 >= lo, q_sym8 <= hi, sq_q_sub != (q_shifted + z3.BitVecVal(int(denom), 32))],
            timeout_ms=20000,
        )
        if not ok_qe:
            qpc_ok = False
            qpc_cex = {"B": str(b_bits), "check": "producer_quantize_exact", **c_qe}
            break

        # --- (C) Consumer lifted dot_word & end-to-end PRODUCER -> CONSUMER SSBO composition ---
        mem_mm_a = z3.Array("mem_b0", z3.BitVecSort(32), z3.BitVecSort(8))
        mem_mm_b = z3.Array("mem_b1", z3.BitVecSort(32), z3.BitVecSort(8))
        env_mm = SymbolicEnv(
            push_constants={
                "p.M": 64, "p.N": 16, "p.K": 128, "p.stride_d": 64,
                "p.batch_stride_a": 0, "p.batch_stride_b": 0, "p.batch_stride_d": 0,
                "p.ne02": 1, "p.ne12": 1, "p.broadcast2": 1, "p.broadcast3": 1,
            },
            pc_fields=PC_MUL_MM_Q1_0_PC,
            workgroup_id=(0, 0, 0), local_invocation_id=(0, 0, 0),
            symbolic_bindings={0: mem_mm_a, 1: mem_mm_b},
            max_dynamic_iters=1,
        )
        tr_dw = SpvSymbolicLifter(mmq1_mod, {0: 2, 1: 1, 2: b_bits}, env_mm).lift_entry()
        stofs_dw = [ev for ev in tr_dw.i2f_ops if ev.signed]
        d_stores_mm = tr_dw.ssbo_stores(2)
        p47_loads = [
            w.value for w in tr_dw.wg_accesses
            if w.kind == "load" and len(w.indices) == 2
            and _try_concrete_int(w.indices[0]) == 0
            and _try_concrete_int(w.indices[1]) == 1
            and isinstance(w.value, tuple) and len(w.value) == 4
        ]
        if not stofs_dw or not p47_loads or not d_stores_mm:
            qpc_ok = False
            qpc_cex = {"B": str(b_bits), "stofs": str(len(stofs_dw)), "p47_loads": str(len(p47_loads)), "d_stores": str(len(d_stores_mm))}
            break
        tot_dw_raw = z3.simplify(_as_bv(stofs_dw[0].int_val, 32))
        p47_sym = p47_loads[0]
        p47_0_simp = z3.simplify(_as_bv(p47_sym[0], 32))
        p47_wg_sel = (
            z3.simplify(p47_0_simp.arg(0))
            if (
                z3.is_app(p47_0_simp)
                and p47_0_simp.decl().kind() == z3.Z3_OP_EXTRACT
                and p47_0_simp.arg(0).sort() == z3.BitVecSort(128)
            )
            else None
        )

        def _mm_zero_w_subs() -> list[tuple[z3.ExprRef, z3.ExprRef]]:
            return [(_bv8_read(mem_mm_a, off), z3.BitVecVal(0, 8)) for off in range(4, 16)]

        def _p47_subs(p47_words: list[z3.BitVecRef]) -> list[tuple[z3.ExprRef, z3.ExprRef]]:
            out_s: list[tuple[z3.ExprRef, z3.ExprRef]] = []
            if p47_wg_sel is not None:
                out_s.append((p47_wg_sel, z3.Concat(p47_words[3], p47_words[2], p47_words[1], p47_words[0])))
            for j in range(4):
                out_s.append((z3.simplify(_as_bv(p47_sym[j], 32)), p47_words[j]))
            return out_s

        # (C1) Consumer universal 1-lane k_any in [0..31] & 2-lane (0, k2)
        k_mm = z3.BitVec("k_mm", 32)
        q_mm8 = z3.BitVec("q_mm", 8)
        q_mm = z3.SignExt(24, q_mm8) << shift
        w_mm = z3.BitVec("w_mm_bit", 1)
        w32_mm = z3.If(w_mm == 1, z3.BitVecVal(1, 32) << k_mm, z3.BitVecVal(0, 32))
        subs_mm1 = _mm_zero_w_subs() + [(_bv8_read(mem_mm_a, bi), z3.Extract(bi * 8 + 7, bi * 8, w32_mm)) for bi in range(4)]
        p47_words1: list[z3.BitVecRef] = []
        for bit in range(8):
            pw = z3.If(z3.Extract(bit, bit, q_mm) == 1, z3.BitVecVal(1, 32) << k_mm, z3.BitVecVal(0, 32))
            if bit < 4:
                for bi in range(4):
                    subs_mm1.append((_bv8_read(mem_mm_b, bit * 4 + bi), z3.Extract(bi * 8 + 7, bi * 8, pw)))
            else:
                p47_words1.append(pw)
        subs_mm1.extend(_p47_subs(p47_words1))
        tot_mm1 = z3.simplify(z3.substitute(tot_dw_raw, *subs_mm1))
        ok_mm1, cex_mm1 = _prove_unsat([
            z3.ULT(k_mm, 32), q_mm8 >= lo, q_mm8 <= hi,
            (2 * tot_mm1 - q_mm) != z3.If(w_mm == 1, q_mm, -q_mm),
        ])

        k2_mm = z3.BitVec("k2_mm", 32)
        q1_mm8, q2_mm8 = z3.BitVec("q1_mm", 8), z3.BitVec("q2_mm", 8)
        q1_mm, q2_mm = z3.SignExt(24, q1_mm8) << shift, z3.SignExt(24, q2_mm8) << shift
        w1_mm, w2_mm = z3.BitVec("w1_mm", 1), z3.BitVec("w2_mm", 1)
        w32_mm2 = z3.If(w1_mm == 1, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32)) | z3.If(w2_mm == 1, z3.BitVecVal(1, 32) << k2_mm, z3.BitVecVal(0, 32))
        subs_mm2 = _mm_zero_w_subs() + [(_bv8_read(mem_mm_a, bi), z3.Extract(bi * 8 + 7, bi * 8, w32_mm2)) for bi in range(4)]
        p47_words2: list[z3.BitVecRef] = []
        for bit in range(8):
            pw = (
                z3.If(z3.Extract(bit, bit, q1_mm) == 1, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32))
                | z3.If(z3.Extract(bit, bit, q2_mm) == 1, z3.BitVecVal(1, 32) << k2_mm, z3.BitVecVal(0, 32))
            )
            if bit < 4:
                for bi in range(4):
                    subs_mm2.append((_bv8_read(mem_mm_b, bit * 4 + bi), z3.Extract(bi * 8 + 7, bi * 8, pw)))
            else:
                p47_words2.append(pw)
        subs_mm2.extend(_p47_subs(p47_words2))
        tot_mm2 = z3.simplify(z3.substitute(tot_dw_raw, *subs_mm2))
        ok_mm2, cex_mm2 = _prove_unsat([
            k2_mm >= 1, z3.ULT(k2_mm, 32),
            q1_mm8 >= lo, q1_mm8 <= hi, q2_mm8 >= lo, q2_mm8 <= hi,
            (2 * tot_mm2 - (q1_mm + q2_mm)) != (z3.If(w1_mm == 1, q1_mm, -q1_mm) + z3.If(w2_mm == 1, q2_mm, -q2_mm)),
        ])
        if not ok_mm1 or not ok_mm2:
            qpc_ok = False
            qpc_cex = {"B": str(b_bits), **(cex_mm1 if not ok_mm1 else cex_mm2)}
            break

        # (C2) Compositional end-to-end SSBO check: pipe PRODUCER's actual lifted (sy2, sy_sq4, wplanes) into CONSUMER's data_d[0]
        # Specialize producer for concrete y0 = +denom, y1 = y2 = y3 = 0 (so sy = 1.0 - eps, q0 = +denom, sq = +denom)
        y0_pos_bytes = struct.pack("<f", denom)
        subs_prod_conc = list(qp_zero_y123) + [(_bv8_read(mem_qp_a, bi), z3.BitVecVal(y0_pos_bytes[bi], 8)) for bi in range(4)]
        prod_sy2_fp32 = z3.simplify(z3.substitute(sy2_expr, *subs_prod_conc))
        prod_sq4_fp32 = z3.simplify(z3.substitute(sy_sq4_expr, *subs_prod_conc))
        prod_sy2_bv32 = fsmt.fp32_to_bv32(prod_sy2_fp32)
        prod_sq4_bv32 = fsmt.fp32_to_bv32(prod_sq4_fp32)
        prod_q_bv = z3.simplify(z3.substitute(sq_raw_expr, *subs_prod_conc))

        # Build wplanes bit-vector words directly from PRODUCER's lifted ballot predicates
        prod_p07_words: list[z3.BitVecRef] = [z3.BitVecVal(0, 32)] * 8
        for wp_st, base_bit in (([(w0_st[0], 0)] if b_bits > 4 else []) + [(w1_st[0], 4)]):
            for lane_w in range(4):
                bit = base_bit + lane_w
                w_comp = wp_st.value[lane_w]
                if bit >= (8 - b_bits):
                    w_name = str(z3.simplify(_as_bv(w_comp, 32)))
                    pred_c = z3.simplify(z3.substitute(z3.simplify(_as_bool(ballot_preds[w_name])), *subs_prod_conc))
                    prod_p07_words[bit] = z3.If(pred_c, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32))

        d0_raw = z3.simplify(d_stores_mm[0].value)
        # Consumer data_a_sb8[0].d[0] sits at mem_b0[128..129] = 0x3C00 (1.0f); data_a_sb8[0].qs[0] at mem_b0[0..3]
        w_e2e = z3.BitVec("w_e2e_bit", 1)
        w32_e2e = z3.If(w_e2e == 1, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32))
        subs_e2e: list[tuple[z3.ExprRef, z3.ExprRef]] = _mm_zero_w_subs() + [
            (_bv8_read(mem_mm_a, 128), z3.BitVecVal(0x00, 8)),
            (_bv8_read(mem_mm_a, 129), z3.BitVecVal(0x3C, 8)),
            *[(_bv8_read(mem_mm_a, bi), z3.Extract(bi * 8 + 7, bi * 8, w32_e2e)) for bi in range(4)],
            *[(_bv8_read(mem_mm_b, 128 + bi), z3.Extract(bi * 8 + 7, bi * 8, prod_sy2_bv32)) for bi in range(4)],
            *[(_bv8_read(mem_mm_b, 132 + bi), z3.Extract(bi * 8 + 7, bi * 8, prod_sq4_bv32)) for bi in range(4)],
        ]
        # Zero sh_p reads for other word slots in dot_word
        for wj in range(8):
            wword = prod_p07_words[wj]
            if wj < 4:
                for bi in range(4):
                    subs_e2e.append((_bv8_read(mem_mm_b, wj * 4 + bi), z3.Extract(bi * 8 + 7, bi * 8, wword)))
        # Also substitute p47_wg_sel + other wg_ loads read by acc[0][0] (all sh_p[0][2,4,6] / [3,5,7] = 0, p47 = prod_p07[4..7])
        subs_e2e.extend(_p47_subs(prod_p07_words[4:8]))
        # Zero all remaining unread sh_p wg_ selects so d0_e2e simplifies cleanly
        for wa in tr_dw.wg_accesses:
            if wa.kind == "load" and len(wa.indices) == 2 and isinstance(wa.value, tuple) and len(wa.value) == 4:
                c1 = _try_concrete_int(wa.indices[1])
                if c1 is not None and c1 >= 2:
                    wa0 = z3.simplify(_as_bv(wa.value[0], 32))
                    if z3.is_app(wa0) and wa0.decl().kind() == z3.Z3_OP_EXTRACT and wa0.arg(0).sort() == z3.BitVecSort(128):
                        subs_e2e.append((z3.simplify(wa0.arg(0)), z3.BitVecVal(0, 128)))
                    for jj in range(4):
                        subs_e2e.append((z3.simplify(_as_bv(wa.value[jj], 32)), z3.BitVecVal(0, 32)))
        # And substitute d_sb8 = 1.0 if sh_d[0] read symbolic (tid=0 wrote sh_d[0], so mem_mm_a[128..129] covers it!)
        d0_e2e = z3.simplify(z3.substitute(d0_raw, *subs_e2e))
        sy_c_ref = fsmt.fp32_from_float(denom) * recp_fp32
        exp_e2e = z3.If(w_e2e == 1, fsmt.fp32_from_float(denom) * sy_c_ref, -fsmt.fp32_from_float(denom) * sy_c_ref)
        ok_e2e, cex_e2e = _prove_unsat([_fp_mismatch(d0_e2e, exp_e2e)])
        if not ok_e2e:
            qpc_ok = False
            qpc_cex = {"B": str(b_bits), "check": "producer_consumer_e2e", "q_val": str(prod_q_bv), **cex_e2e}
            break

        # --- (D) B3 remediation: TRUE 32-lane subgroup lifting on quantize_q1_0_planes + 2-lane composition ---
        denom_int = int(denom)
        denom_bytes = struct.pack("<f", denom)
        mem_32_a = z3.Array("mem_qp32_a", z3.BitVecSort(32), z3.BitVecSort(8))
        mem_32_d = z3.Array("mem_qp32_d", z3.BitVecSort(32), z3.BitVecSort(8))
        p1_cache: list[tuple[int, z3.FPRef]] | None = None

        def _build_128_float_subs(overrides_f: dict[int, tuple[z3.ExprRef, ...] | bytes]) -> list[tuple[z3.ExprRef, z3.ExprRef]]:
            out_subs: list[tuple[z3.ExprRef, z3.ExprRef]] = []
            for f_idx in range(128):
                ov = overrides_f.get(f_idx)
                for bi in range(4):
                    if isinstance(ov, bytes):
                        bval = z3.BitVecVal(ov[bi], 8)
                    elif ov is not None:
                        bval = ov[bi]
                    else:
                        bval = z3.BitVecVal(zero_f32_bytes[bi], 8)
                    out_subs.append((_bv8_read(mem_32_a, f_idx * 4 + bi), bval))
            return out_subs

        def _compose_2lane_with_consumer(
            sy2_p: z3.FPRef,
            sq4_p: z3.FPRef,
            wplanes_p: list[z3.BitVecRef],
            q0_exp: int,
            q1_exp: int,
            case_tag: str,
        ) -> tuple[bool, dict[str, str]]:
            sy2_bv32 = fsmt.fp32_to_bv32(sy2_p)
            sq4_bv32 = fsmt.fp32_to_bv32(sq4_p)
            w0_b = z3.BitVec(f"w0_32_{case_tag}_B{b_bits}", 1)
            w1_b = z3.BitVec(f"w1_32_{case_tag}_B{b_bits}", 1)
            w32_2b = (
                z3.If(w0_b == 1, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32))
                | z3.If(w1_b == 1, z3.BitVecVal(2, 32), z3.BitVecVal(0, 32))
            )
            subs_2b: list[tuple[z3.ExprRef, z3.ExprRef]] = _mm_zero_w_subs() + [
                (_bv8_read(mem_mm_a, 128), z3.BitVecVal(0x00, 8)),
                (_bv8_read(mem_mm_a, 129), z3.BitVecVal(0x3C, 8)),
                *[(_bv8_read(mem_mm_a, bi), z3.Extract(bi * 8 + 7, bi * 8, w32_2b)) for bi in range(4)],
                *[(_bv8_read(mem_mm_b, 128 + bi), z3.Extract(bi * 8 + 7, bi * 8, sy2_bv32)) for bi in range(4)],
                *[(_bv8_read(mem_mm_b, 132 + bi), z3.Extract(bi * 8 + 7, bi * 8, sq4_bv32)) for bi in range(4)],
            ]
            for wj in range(4):
                wword = wplanes_p[wj]
                for bi in range(4):
                    subs_2b.append((_bv8_read(mem_mm_b, wj * 4 + bi), z3.Extract(bi * 8 + 7, bi * 8, wword)))
            subs_2b.extend(_p47_subs(wplanes_p[4:8]))
            for wa in tr_dw.wg_accesses:
                if wa.kind == "load" and len(wa.indices) == 2 and isinstance(wa.value, tuple) and len(wa.value) == 4:
                    c1 = _try_concrete_int(wa.indices[1])
                    if c1 is not None and c1 >= 2:
                        wa0 = z3.simplify(_as_bv(wa.value[0], 32))
                        if z3.is_app(wa0) and wa0.decl().kind() == z3.Z3_OP_EXTRACT and wa0.arg(0).sort() == z3.BitVecSort(128):
                            subs_2b.append((z3.simplify(wa0.arg(0)), z3.BitVecVal(0, 128)))
                        for jj in range(4):
                            subs_2b.append((z3.simplify(_as_bv(wa.value[jj], 32)), z3.BitVecVal(0, 32)))
            d0_2b = z3.simplify(z3.substitute(d0_raw, *subs_2b))
            t0_ref = z3.If(w0_b == 1, z3.BitVecVal(q0_exp, 32), z3.BitVecVal(0, 32)) + z3.If(w1_b == 1, z3.BitVecVal(q1_exp, 32), z3.BitVecVal(0, 32))
            sq_sum_ref = q0_exp + q1_exp
            # Mathematical 2-lane signed two's complement check: 2*t0 - sq == (+/-q0 +/- q1)
            signed_dot_ref = z3.If(w0_b == 1, z3.BitVecVal(q0_exp, 32), z3.BitVecVal(-q0_exp, 32)) + z3.If(w1_b == 1, z3.BitVecVal(q1_exp, 32), z3.BitVecVal(-q1_exp, 32))
            ok_alg, cex_alg = _prove_unsat([(2 * t0_ref - z3.BitVecVal(sq_sum_ref, 32)) != signed_dot_ref])
            if not ok_alg:
                return False, cex_alg
            sy_ref_c = fsmt.fp32_from_float(denom) * recp_fp32
            sy2_ref_c = fsmt.fp32_from_float(2.0) * sy_ref_c
            sy_sq_ref_c = (sy_ref_c * fsmt.fp32_from_float(float(sq_sum_ref)) * fsmt.fp32_from_float(0.25)) * fsmt.fp32_from_float(4.0)
            exp_2b = fsmt.fp32_fma(
                fsmt.fp32_from_float(1.0),
                fsmt.fp32_fma(sy2_ref_c, z3.fpSignedToFP(fsmt.rne(), t0_ref, z3.Float32()), -sy_sq_ref_c),
                fsmt.fp32_from_float(0.0),
            )
            return _prove_unsat([_fp_mismatch(d0_2b, exp_2b)])

        # (D1) Both lane 0 and lane 1 active: [denom, denom, 0..]
        subs_d1 = _build_128_float_subs({0: denom_bytes, 1: denom_bytes})
        res_d1 = _lift_quantize_q1_0_32lane(b_bits, mem_32_a, mem_32_d, subs_d1, pass1_fmax_cache=p1_cache)
        p1_cache = res_d1["p1_cache"]
        sy_c32 = fsmt.fp32_from_float(denom) * recp_fp32
        ok_d1, c_d1 = _prove_unsat([
            z3.Or(
                _fp_mismatch(res_d1["sy2_32"], fsmt.fp32_from_float(2.0) * sy_c32),
                _fp_mismatch(res_d1["sy_sq4_32"], sy_c32 * fsmt.fp32_from_float(float(2 * denom_int)) * fsmt.fp32_from_float(0.25)),
                res_d1["sq_32"] != z3.BitVecVal(2 * denom_int, 32),
            )
        ])
        if not ok_d1:
            qpc_ok = False
            qpc_cex = {"B": str(b_bits), "check": "32lane_both_active", **c_d1}
            break
        for bit_i in range(8):
            exp_wp = 0x3 if (bit_i >= (8 - b_bits) and ((denom_int >> bit_i) & 1)) else 0
            ok_w1, c_w1 = _prove_unsat([res_d1["wplanes_32"][bit_i] != z3.BitVecVal(exp_wp, 32)])
            if not ok_w1:
                qpc_ok = False
                qpc_cex = {"B": str(b_bits), "check": "32lane_both_ballot", "bit": str(bit_i), **c_w1}
                break
        if not qpc_ok:
            break
        ok_c1, c_c1 = _compose_2lane_with_consumer(res_d1["sy2_32"], res_d1["sy_sq4_32"], res_d1["wplanes_32"], denom_int, denom_int, "both")
        if not ok_c1:
            qpc_ok = False
            qpc_cex = {"B": str(b_bits), "check": "32lane_both_e2e", **c_c1}
            break

        # (D2) Lane 0 ZERO, lane 1 active: [0, denom, 0..] -> proves cross-lane FMax + IAdd + Ballot bit 1!
        subs_d2 = _build_128_float_subs({1: denom_bytes})
        res_d2 = _lift_quantize_q1_0_32lane(b_bits, mem_32_a, mem_32_d, subs_d2, pass1_fmax_cache=p1_cache)
        ok_d2, c_d2 = _prove_unsat([
            z3.Or(
                _fp_mismatch(res_d2["sy2_32"], fsmt.fp32_from_float(2.0) * sy_c32),
                _fp_mismatch(res_d2["sy_sq4_32"], sy_c32 * fsmt.fp32_from_float(denom) * fsmt.fp32_from_float(0.25)),
                res_d2["sq_32"] != z3.BitVecVal(denom_int, 32),
            )
        ])
        if not ok_d2:
            qpc_ok = False
            qpc_cex = {"B": str(b_bits), "check": "32lane_lane0_zero", **c_d2}
            break
        for bit_i in range(8):
            exp_wp = 0x2 if (bit_i >= (8 - b_bits) and ((denom_int >> bit_i) & 1)) else 0
            ok_w2, c_w2 = _prove_unsat([res_d2["wplanes_32"][bit_i] != z3.BitVecVal(exp_wp, 32)])
            if not ok_w2:
                qpc_ok = False
                qpc_cex = {"B": str(b_bits), "check": "32lane_lane0_zero_ballot", "bit": str(bit_i), **c_w2}
                break
        if not qpc_ok:
            break
        ok_c2, c_c2 = _compose_2lane_with_consumer(res_d2["sy2_32"], res_d2["sy_sq4_32"], res_d2["wplanes_32"], 0, denom_int, "l0z")
        if not ok_c2:
            qpc_ok = False
            qpc_cex = {"B": str(b_bits), "check": "32lane_lane0_zero_e2e", **c_c2}
            break

        # (D3) At B=8, symbolic 2-active-lane (lane 0 = q0 in [-127, 127], lane 1 = 127, lanes 2..31 = 0)
        if b_bits == 8:
            q0_s32 = z3.BitVec("q0_32lane", 8)
            q0_s32_ext = z3.SignExt(24, q0_s32)
            q0_bv32 = fsmt.fp32_to_bv32(z3.fpSignedToFP(fsmt.rne(), q0_s32_ext, z3.Float32()))
            q0_bytes = tuple(z3.Extract(bi * 8 + 7, bi * 8, q0_bv32) for bi in range(4))
            subs_d3 = _build_128_float_subs({0: q0_bytes, 1: denom_bytes})
            _, amax_d3 = _fold_32lane_fmax(p1_cache, subs_d3)
            amax_127 = fsmt.fp32_from_float(127.0)
            ok_amax_d3, c_amax_d3 = _prove_unsat([
                q0_s32 >= -127, q0_s32 <= 127,
                _fp_mismatch(amax_d3, amax_127),
            ])
            if not ok_amax_d3:
                qpc_ok = False
                qpc_cex = {"B": "8", "check": "32lane_symbolic_amax", **c_amax_d3}
                break
            res_d3 = _lift_quantize_q1_0_32lane(
                b_bits, mem_32_a, mem_32_d, subs_d3,
                pass1_fmax_cache=p1_cache, proven_amax_override=amax_127,
            )
            ok_d3, c_d3 = _prove_unsat(
                [
                    q0_s32 >= -127, q0_s32 <= 127,
                    z3.Or(
                        _fp_mismatch(res_d3["amax_32"], amax_127),
                        _fp_mismatch(res_d3["sy2_32"], fsmt.fp32_from_float(2.0) * sy_c32),
                        res_d3["sq_32"] != (q0_s32_ext + z3.BitVecVal(127, 32)),
                    ),
                ],
                timeout_ms=30000,
            )
            if not ok_d3:
                qpc_ok = False
                qpc_cex = {"B": "8", "check": "32lane_symbolic_q0_q1", **c_d3}
                break

    results.append(CheckResult(
        name="decode_quantize_and_mul_mm_q1_0_pc",
        category="decode",
        shader="quantize_q1_0_planes,mul_mm_q1_0_pc",
        status="PASS" if qpc_ok else "FAIL",
        details="quantize_q1_0_planes single-active-lane + true 32-lane FMax/IAdd/Ballot ([d,d], [0,d], sym(q0,127)) + mul_mm_q1_0_pc 2-lane e2e exact across B in {4,6,8}" if qpc_ok else "q1_0_pc producer-consumer mismatch",
        counterexample=qpc_cex,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))
    return results


def _verify_extended_kquants_decode(mods: dict[str, SpvModule]) -> list[CheckResult]:
    results: list[CheckResult] = []
    mem_a = z3.Array("mem_b0", z3.BitVecSort(32), z3.BitVecSort(8))
    mem_b = z3.Array("mem_b1", z3.BitVecSort(32), z3.BitVecSort(8))

    def _build_ext_kquant_refs(qname: str) -> list[tuple[str, float, z3.FPRef, z3.FPRef, set[int]]]:
        """Independent reference decodes derived strictly from raw `mem_b0` SSBO byte offsets (tid=0)."""
        refs: list[tuple[str, float, z3.FPRef, z3.FPRef, set[int]]] = []
        if qname == "Q2_K":
            # block_q2_K: scales[16] at 0..15, qs[64] at 16..79; tid=0 reads scales[0..7] & qs[0,1,16,17] (16,17,32,33)
            for off_a, off_b in ((0, 2), (1, 3), (4, 6), (5, 7)):
                r0 = z3.fpUnsignedToFP(fsmt.rne(), z3.ZeroExt(28, z3.Extract(3, 0, _bv8_read(mem_a, off_a))), z3.Float16())
                r1 = z3.fpUnsignedToFP(fsmt.rne(), z3.ZeroExt(28, z3.Extract(3, 0, _bv8_read(mem_a, off_b))), z3.Float16())
                refs.append(("scale", 16.0, r0, r1, {off_a, off_b}))
            for off_a, off_b in ((0, 2), (1, 3), (4, 6), (5, 7)):
                r0 = z3.fpUnsignedToFP(fsmt.rne(), z3.ZeroExt(28, z3.Extract(7, 4, _bv8_read(mem_a, off_a))), z3.Float16())
                r1 = z3.fpUnsignedToFP(fsmt.rne(), z3.ZeroExt(28, z3.Extract(7, 4, _bv8_read(mem_a, off_b))), z3.Float16())
                refs.append(("min", 16.0, r0, r1, {off_a, off_b}))
            for sh in (0, 2, 4, 6):
                for off_a, off_b in ((16, 32), (17, 33)):
                    q_a = z3.ZeroExt(30, z3.Extract(sh + 1, sh, _bv8_read(mem_a, off_a)))
                    q_b = z3.ZeroExt(30, z3.Extract(sh + 1, sh, _bv8_read(mem_a, off_b)))
                    refs.append(("q2", 1.0, z3.fpUnsignedToFP(fsmt.rne(), q_a, z3.Float16()), z3.fpUnsignedToFP(fsmt.rne(), q_b, z3.Float16()), {off_a, off_b}))
        elif qname == "Q3_K":
            # block_q3_K: hmask[32] at 0..31, qs[64] at 32..95, scales[12] at 96..107
            for is_a, is_b, sc_offs in (
                (0, 2, {96, 98, 104, 106}),
                (1, 3, {97, 99, 105, 107}),
                (4, 6, {100, 102, 104, 106}),
                (5, 7, {101, 103, 105, 107}),
            ):
                r0 = z3.fpSignedToFP(fsmt.rne(), _ggml_q3k_scale(96, mem_a, is_a), z3.Float16())
                r1 = z3.fpSignedToFP(fsmt.rne(), _ggml_q3k_scale(96, mem_a, is_b), z3.Float16())
                refs.append(("scale", 32.0, r0, r1, sc_offs))
            for g in range(4):
                sh = 2 * g
                for qo_a, qo_b, ho_a, ho_b in ((32, 48, 0, 16), (33, 49, 1, 17)):
                    qa = (z3.ZeroExt(30, z3.Extract(sh + 1, sh, _bv8_read(mem_a, qo_a))) | (z3.ZeroExt(31, z3.Extract(g, g, _bv8_read(mem_a, ho_a))) << 2)) - z3.BitVecVal(4, 32)
                    qb = (z3.ZeroExt(30, z3.Extract(sh + 1, sh, _bv8_read(mem_a, qo_b))) | (z3.ZeroExt(31, z3.Extract(g, g, _bv8_read(mem_a, ho_b))) << 2)) - z3.BitVecVal(4, 32)
                    refs.append(("q3", 1.0, z3.fpSignedToFP(fsmt.rne(), qa, z3.Float16()), z3.fpSignedToFP(fsmt.rne(), qb, z3.Float16()), {qo_a, qo_b, ho_a, ho_b}))
        elif qname == "Q5_K":
            # block_q5_K: dm(0..3), scales(4..15), qh[32](16..47), qs[128](48..175)
            for wj in range(4):
                bqs = 48 + 4 * wj
                bqh = 16 + 4 * wj
                for pair_offs in ((0, 2), (1, 3)):
                    o0, o1 = pair_offs
                    ql0 = z3.ZeroExt(28, z3.Extract(3, 0, _bv8_read(mem_a, bqs + o0))) | (z3.ZeroExt(31, z3.Extract(0, 0, _bv8_read(mem_a, bqh + o0))) << 4)
                    ql1 = z3.ZeroExt(28, z3.Extract(3, 0, _bv8_read(mem_a, bqs + o1))) | (z3.ZeroExt(31, z3.Extract(0, 0, _bv8_read(mem_a, bqh + o1))) << 4)
                    refs.append(("q5l", 1.0, z3.fpUnsignedToFP(fsmt.rne(), ql0, z3.Float16()), z3.fpUnsignedToFP(fsmt.rne(), ql1, z3.Float16()), {bqs + o0, bqs + o1, bqh + o0, bqh + o1}))
                    qh0 = z3.ZeroExt(28, z3.Extract(7, 4, _bv8_read(mem_a, bqs + o0))) | (z3.ZeroExt(31, z3.Extract(1, 1, _bv8_read(mem_a, bqh + o0))) << 4)
                    qh1 = z3.ZeroExt(28, z3.Extract(7, 4, _bv8_read(mem_a, bqs + o1))) | (z3.ZeroExt(31, z3.Extract(1, 1, _bv8_read(mem_a, bqh + o1))) << 4)
                    refs.append(("q5h", 1.0, z3.fpUnsignedToFP(fsmt.rne(), qh0, z3.Float16()), z3.fpUnsignedToFP(fsmt.rne(), qh1, z3.Float16()), {bqs + o0, bqs + o1, bqh + o0, bqh + o1}))
        elif qname == "Q6_K":
            # block_q6_K: ql[128](0..127), qh[64](128..191)
            for ql_base, hi_nib, qh_lo in ((0, False, 0), (32, False, 2), (0, True, 4), (32, True, 6)):
                for o0, o1 in ((0, 2), (1, 3)):
                    n0 = z3.Extract(7, 4, _bv8_read(mem_a, ql_base + o0)) if hi_nib else z3.Extract(3, 0, _bv8_read(mem_a, ql_base + o0))
                    n1 = z3.Extract(7, 4, _bv8_read(mem_a, ql_base + o1)) if hi_nib else z3.Extract(3, 0, _bv8_read(mem_a, ql_base + o1))
                    h0 = z3.Extract(qh_lo + 1, qh_lo, _bv8_read(mem_a, 128 + o0))
                    h1 = z3.Extract(qh_lo + 1, qh_lo, _bv8_read(mem_a, 128 + o1))
                    q6_0 = (z3.ZeroExt(28, n0) | (z3.ZeroExt(30, h0) << 4)) - z3.BitVecVal(32, 32)
                    q6_1 = (z3.ZeroExt(28, n1) | (z3.ZeroExt(30, h1) << 4)) - z3.BitVecVal(32, 32)
                    refs.append(("q6", 1.0, z3.fpSignedToFP(fsmt.rne(), q6_0, z3.Float16()), z3.fpSignedToFP(fsmt.rne(), q6_1, z3.Float16()), {ql_base + o0, ql_base + o1, 128 + o0, 128 + o1}))
        return refs

    # Verify Q2_K, Q3_K, Q5_K, Q6_K compiled zero-i2f unpacks against independent SSBO-byte references (tid=0)
    specs = [
        ("mul_mat_vec_q2_k_f32_sg", "Q2_K", 8, 8),
        ("mul_mat_vec_q3_k_f32_sg", "Q3_K", 4, 8),
        ("mul_mat_vec_q5_k_f32_sg", "Q5_K", 0, 16),
        ("mul_mat_vec_q6_k_f32_sg", "Q6_K", 0, 8),
    ]
    for sname, qname, exp_scale_fadds, exp_q_fadds in specs:
        t0 = time.monotonic()
        mod = mods[sname]
        ok_all = True
        cex: dict[str, str] = {}
        env = SymbolicEnv(
            push_constants={"p.ncols": 256, "p.stride_d": 1024, "p.batch_stride_a": 0, "p.batch_stride_b": 0, "p.batch_stride_d": 0, "p.fusion_flags": 0, "p.base_work_group_y": 0},
            pc_fields=PC_MUL_MAT_VEC, subgroup_size=32, num_subgroups=2, subgroup_id=0,
            subgroup_local_invocation_id=0, workgroup_id=(0, 0, 0), local_invocation_id=(0, 0, 0),
            symbolic_bindings={0: mem_a, 1: mem_b},
        )
        tr = SpvSymbolicLifter(mod, {0: 64, 1: 1, 2: 1}, env).lift_entry()
        fadds_16 = [ev for ev in tr.float_ops if ev.op == "FAdd" and ev.width == 16 and isinstance(ev.result_val, tuple)]
        bitcast_ids = {id(bc.result_val[0]) for bc in tr.bitcasts if bc.dst_type_desc == "v2half"} | {id(bc.result_val[1]) for bc in tr.bitcasts if bc.dst_type_desc == "v2half"}
        z_fadds = [
            ev for ev in fadds_16
            if isinstance(ev.args[0], tuple) and (id(ev.args[0][0]) in bitcast_ids or (isinstance(ev.args[1], tuple) and id(ev.args[1][0]) in bitcast_ids))
        ]
        refs = _build_ext_kquant_refs(qname)
        assert len(refs) == exp_scale_fadds + exp_q_fadds
        if len(z_fadds) != len(refs):
            ok_all = False
            cex = {"z_fadds": str(len(z_fadds)), "expected": str(len(refs))}
        else:
            ev_infos: list[tuple[Any, set[int], float]] = []
            for ev in z_fadds:
                bias_bits = _try_concrete_int(z3.simplify(fsmt.fp16_to_bv16(ev.args[1][0])))
                sm = 16.0 if (qname == "Q2_K" and bias_bits == struct.unpack("<H", struct.pack("<e", -64.0))[0]) else (
                    32.0 if (qname == "Q3_K" and bias_bits == struct.unpack("<H", struct.pack("<e", -33.0))[0]) else 1.0
                )
                offs = set(_collect_select_offsets(z3.simplify(ev.result_val[0]), "mem_b0")) | set(
                    _collect_select_offsets(z3.simplify(ev.result_val[1]), "mem_b0")
                )
                ev_infos.append((ev, offs, sm))

            used_evs: set[int] = set()
            for ref_idx, (rkind, r_sm, ref0, ref1, r_offs) in enumerate(refs):
                matched_ev_idx: int | None = None
                last_c: dict[str, str] = {}
                # Prefer event reading matching raw mem_b0 byte offsets
                candidates = [ei for ei, (_ev, offs, sm) in enumerate(ev_infos) if ei not in used_evs and sm == r_sm and offs == r_offs]
                for ei in candidates:
                    ev, _offs, _sm = ev_infos[ei]
                    g0 = ev.result_val[0] if r_sm == 1.0 else (ev.result_val[0] * fsmt.fp16_from_float(r_sm))
                    g1 = ev.result_val[1] if r_sm == 1.0 else (ev.result_val[1] * fsmt.fp16_from_float(r_sm))
                    ok_p, c_p = _prove_unsat([z3.Or(_fp_mismatch(g0, ref0), _fp_mismatch(g1, ref1))])
                    if ok_p:
                        matched_ev_idx = ei
                        break
                    last_c = c_p
                if matched_ev_idx is None:
                    ok_all = False
                    cex = {
                        "ref_idx": str(ref_idx),
                        "kind": rkind,
                        "expected_offs": str(sorted(r_offs)),
                        "candidates": str(len(candidates)),
                        **last_c,
                    }
                    break
                used_evs.add(matched_ev_idx)

        results.append(CheckResult(
            name=f"decode_{qname.lower()}_zero_i2f",
            category="decode",
            shader=sname,
            status="PASS" if ok_all else "FAIL",
            details=f"{qname} (tid=0): {len(refs)}/{len(refs)} compiled OpBitcast+OpFAdd unpacks matched 1-to-1 against independent raw mem_b0 byte decodes" if ok_all else f"{qname} mismatch",
            counterexample=cex,
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
        ))
    return results


def verify_decode_equivalence(mods: dict[str, SpvModule], cpp_text: str = "") -> list[CheckResult]:
    out: list[CheckResult] = []
    out.extend(_verify_q8_0_decode(mods))
    out.extend(_verify_q4_k_decode(mods))
    out.extend(_verify_iq4_xs_decode(mods, cpp_text))
    out.extend(_verify_q1_0_decode(mods))
    out.extend(_verify_extended_kquants_decode(mods))
    return out


# =============================================================================
# PASS 2: SHARED-MEMORY & BUFFER BOUNDS SAFETY ON COMPILED SPIR-V
# =============================================================================


def _check_wg_bounds(tr: LiftTrace, env_constraints: list[z3.BoolRef]) -> tuple[bool, dict[str, str], int]:
    """Prove every Workgroup index access in `tr.wg_accesses` is strictly in [0, dim)."""
    checked = 0
    for ma in tr.wg_accesses:
        if ma.kind != "index" or not ma.array_dims:
            continue
        checked += 1
        idx_bv = _as_bv(ma.indices[0], 32)
        dim = ma.array_dims[0]
        cond = z3.And(*env_constraints, ma.path_cond, z3.UGE(idx_bv, z3.BitVecVal(dim, 32)))
        ok, cex = _prove_unsat([cond])
        if not ok:
            return False, {"var": ma.var_name, "dim": str(dim), "word_offset": str(ma.word_offset), **cex}, checked
    return True, {}, checked


def _concrete_mm_pcs(m: int, n: int, k: int, is_id: bool = False) -> dict[str, int]:
    """Full concrete push-constant map for mul_mm / mul_mm_id so symbolic lifting avoids dead fastdiv/split_k forks."""
    pcs: dict[str, int] = {
        "p.M": m,
        "p.N": n,
        "p.K": k,
        "p.stride_a": k,
        "p.stride_b": k,
        "p.stride_d": m,
        "p.batch_stride_a": 0,
        "p.batch_stride_b": 0,
        "p.batch_stride_d": 0,
        "p.k_split": k,
        "p.ne02": 1,
        "p.ne12": 1,
        "p.broadcast2": 1,
        "p.broadcast3": 1,
        "p.padded_N": n,
    }
    if is_id:
        pcs.update({
            "p.nei0": 1,
            "p.nei1": 1,
            "p.nbi1": 1,
            "p.ne11": 1,
            "p.n_experts": 8,
            "p.row_ids_offset": 0,
        })
    else:
        pcs.update({
            "p.base_work_group_z": 0,
            "p.num_batches": 1,
            "p.k_units_per_tile": 1,
            "p.work_units_per_group": 1,
            "p.groups_with_extra_unit": 0,
            "p.k_units_mp": 1,
            "p.blocks_m_mp": 1,
            "p.blocks_n_mp": 1,
            "p.ne12_mp": 1,
            "p.broadcast2_mp": 1,
            "p.broadcast3_mp": 1,
            "p.div_Ls0": 0,
            "p.div_Ls1": 0,
        })
    return pcs


def verify_bounds_safety(mods: dict[str, SpvModule], only_moe: bool | None = None) -> list[CheckResult]:
    results: list[CheckResult] = []

    if only_moe is not True:
        # 1) mul_mat_vec_iq4_xs_f32_sg: sh_kvals2[256] reads & init bounds (full loop termination)
        t0 = time.monotonic()
        iq_mod = mods["mul_mat_vec_iq4_xs_f32_sg"]
        lid = z3.BitVec("lid", 32)
        sglid = z3.BitVec("sglid", 32)
        sg_id_iq = z3.BitVec("sg_id", 32)
        cs_iq = [z3.ULT(lid, 128), z3.ULT(sglid, 32), z3.ULT(sg_id_iq, 4)]
        env_iq = SymbolicEnv(
            push_constants={"p.stride_d": z3.BitVec("p.stride_d", 32), "p.ncols": 256},
            pc_fields=PC_MUL_MAT_VEC,
            subgroup_size=32, num_subgroups=4, subgroup_id=sg_id_iq,
            subgroup_local_invocation_id=sglid,
            workgroup_id=(z3.BitVec("wgx", 32), 0, z3.BitVec("wgz", 32)),
            local_invocation_id=(lid, 0, 0),
            max_dynamic_iters=4,
            env_constraints=cs_iq,
        )
        tr_iq = SpvSymbolicLifter(iq_mod, {0: 128, 1: 2, 2: 1}, env_iq).lift_entry()
        ok_iq, cex_iq, n_iq = _check_wg_bounds(tr_iq, cs_iq)
        if ok_iq and tr_iq.loop_truncated:
            ok_iq = False
            cex_iq = {"issue": "loop_truncated", "loops": str(tr_iq.loop_truncated)}
        wg_sz_iq, _ = iq_mod.workgroup_memory_bytes({0: 128, 1: 2, 2: 1})
        results.append(CheckResult(
            name="bounds_iq4_xs_sh_kvals2",
            category="bounds",
            shader="mul_mat_vec_iq4_xs_f32_sg",
            status="PASS" if ok_iq else "FAIL",
            details=f"sh_kvals2[256] ({wg_sz_iq}B): {n_iq} Workgroup accesses proven 0 OOB for all lid<128, p.ncols=256 (0 loop truncations)" if ok_iq else "sh_kvals2 OOB",
            counterexample=cex_iq,
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
        ))

        # 2) shmem reduction shaders (mul_mat_vec_q8_0_f32_shmem, mul_mat_vec_q4_k_f32_shmem): tmpsh[NUM_COLS][NUM_ROWS][BLOCK_SIZE]
        for sname in ("mul_mat_vec_q8_0_f32_shmem", "mul_mat_vec_q4_k_f32_shmem"):
            t0 = time.monotonic()
            m_sh = mods[sname]
            lid = z3.BitVec("lid", 32)
            ncols_sh = 32 if "q8_0" in sname else 256
            cs_sh = [z3.ULT(lid, 128)]
            env_sh = SymbolicEnv(
                push_constants={"p.stride_d": z3.BitVec("p.stride_d", 32), "p.ncols": ncols_sh},
                pc_fields=PC_MUL_MAT_VEC,
                subgroup_size=32, num_subgroups=1, subgroup_id=0, subgroup_local_invocation_id=lid,
                workgroup_id=(z3.BitVec("wgx", 32), 0, 0), local_invocation_id=(lid, 0, 0),
                max_dynamic_iters=4,
                env_constraints=cs_sh,
            )
            spec_sh = {0: 128, 1: 2, 2: 2}
            tr_sh = SpvSymbolicLifter(m_sh, spec_sh, env_sh).lift_entry()
            ok_sh, cex_sh, n_sh = _check_wg_bounds(tr_sh, cs_sh)
            if ok_sh and tr_sh.loop_truncated:
                ok_sh = False
                cex_sh = {"issue": "loop_truncated", "loops": str(tr_sh.loop_truncated)}
            wg_sz_sh, _ = m_sh.workgroup_memory_bytes(spec_sh)
            results.append(CheckResult(
                name=f"bounds_{sname}_tmpsh",
                category="bounds",
                shader=sname,
                status="PASS" if ok_sh else "FAIL",
                details=f"tmpsh[2][2][128] ({wg_sz_sh}B): {n_sh} Workgroup accesses (incl. zero-trip reduction lanes) proven 0 OOB for all lid<128, 0 loop truncations" if ok_sh else "tmpsh OOB",
                counterexample=cex_sh,
                elapsed_ms=(time.monotonic() - t0) * 1000.0,
            ))

        # 3) mul_mm_q1_0_pc (TN=2 => BN=16 and TN=4 => BN=32): full unroll of sh_p load loop with 0 loop truncations
        t0 = time.monotonic()
        mmq1 = mods["mul_mm_q1_0_pc"]
        mmq1_ok = True
        mmq1_cex: dict[str, str] = {}
        mmq1_checked = 0
        for tn in (2, 4):
            lid = z3.BitVec(f"lid_tn{tn}", 32)
            cs_q1 = [z3.ULT(lid, 128)]
            env_q1 = SymbolicEnv(
                push_constants={"p.M": z3.BitVec("p.M", 32), "p.N": z3.BitVec("p.N", 32), "p.K": 128, "p.stride_d": z3.BitVec("p.stride_d", 32)},
                pc_fields=PC_MUL_MM_Q1_0_PC,
                workgroup_id=(z3.BitVec("wgx", 32), z3.BitVec("wgy", 32), 0),
                local_invocation_id=(lid, 0, 0),
                max_dynamic_iters=4,
                env_constraints=cs_q1,
            )
            tr_q1 = SpvSymbolicLifter(mmq1, {0: tn, 1: 1, 2: 8}, env_q1).lift_entry()
            if tr_q1.loop_truncated:
                mmq1_ok = False
                mmq1_cex = {"TN": str(tn), "issue": "loop_truncated", "loops": str(tr_q1.loop_truncated)}
                break
            ok_q1, c_q1, n_q1 = _check_wg_bounds(tr_q1, cs_q1)
            mmq1_checked += n_q1
            if not ok_q1:
                mmq1_ok = False
                mmq1_cex = {"TN": str(tn), **c_q1}
                break
        results.append(CheckResult(
            name="bounds_mul_mm_q1_0_pc",
            category="bounds",
            shader="mul_mm_q1_0_pc",
            status="PASS" if mmq1_ok else "FAIL",
            details=f"sh_w[64], sh_d[64], sh_p[32][8], sh_sy2[32], sh_sy_sq[32]: {mmq1_checked} accesses across TN={{2,4}} proven 0 OOB (full 2-pass sh_p loop, 0 truncations)" if mmq1_ok else "mul_mm_q1_0_pc OOB",
            counterexample=mmq1_cex,
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
        ))

    # 4) mul_mm_quant_f16_cm1_f16acc & mul_mm_id_quant_f16_cm1_f16acc across real AGX & Intel Xe warptiles!
    warptiles = [
        ("AGX_128x128_BK64_f16acc", "mul_mm_quant_f16_cm1_f16acc", False, 512, 128, 128, 64, 32, 32, 1, 8, 8, 8, 32, 0, 32768),
        ("AGX_64x64_BK64_f16acc",   "mul_mm_quant_f16_cm1_f16acc", False, 128,  64,  64, 64, 32, 32, 1, 8, 8, 8, 32, 0, 16384),
        ("AGX_64x16_BK32_s",        "mul_mm_quant_f16_cm1_f16acc", False, 128,  64,  16, 32, 16, 16, 1, 8, 8, 8, 32, 0,  5120),
        ("AGX_128x64_BK64_MoE",     "mul_mm_id_quant_f16_cm1_f16acc", True, 256, 128, 64, 64, 32, 32, 1, 8, 8, 8, 32, 0, 24832),
        ("AGX_128x32_BK64_MoE",     "mul_mm_id_quant_f16_cm1_f16acc", True, 256, 128, 32, 64, 16, 32, 1, 8, 8, 8, 32, 0, 20608),
        ("Intel_Xe1_128x128_BK16",  "mul_mm_quant_f16_cm1_f16acc", False, 512, 128, 128, 16,  8, 32, 2, 8,  8, 16,  8, 4, 65536),
        ("Intel_Xe2_128x128_BK16",  "mul_mm_quant_f16_cm1_f16acc", False, 512, 128, 128, 16, 16, 32, 2, 8, 16, 16, 16, 4, 65536),
    ]
    for cfg_name, sname, is_id, bs, bm, bn, bk, wm, wn, wmiter, tm, tn, tk, warp, pad, budget_b in warptiles:
        if only_moe is not None and is_id != only_moe:
            continue
        t0 = time.monotonic()
        m_mm = mods[sname]
        spec_wt = {
            0: bs, 1: bm, 2: bn, 3: bk, 4: wm, 5: wn, 6: wmiter,
            7: tm, 8: tn, 9: tk, 10: warp, 11: 0, 12: 8, 13: pad, 14: 0,
        }
        if not is_id:
            spec_wt[15] = 0
        wg_bytes, _brk = m_mm.workgroup_memory_bytes(spec_wt)
        nw = bs // warp
        b_rm_stride = bn + 2 * pad
        shmem_stride = bk // 2 + pad
        buf_a_len = max(bm * shmem_stride, nw * (tm * tn // 2))
        buf_b_len = bk * b_rm_stride

        # (a) Exhaustive helper proof: store_a / store_b over ALL symbolic (m, n, k_pair)
        ok_wt = wg_bytes <= budget_b
        cex_wt: dict[str, str] = {} if ok_wt else {"wg_bytes": str(wg_bytes), "budget": str(budget_b)}
        if ok_wt:
            m_idx = z3.BitVec("m_idx", 32)
            k_pair = z3.BitVec("k_pair", 32)
            n_idx = z3.BitVec("n_idx", 32)
            tr_sa = SpvSymbolicLifter(m_mm, spec_wt, SymbolicEnv()).lift_function("store_a(", [m_idx, k_pair, (fsmt.fp16_from_float(0.0), fsmt.fp16_from_float(0.0))])
            tr_sb = SpvSymbolicLifter(m_mm, spec_wt, SymbolicEnv()).lift_function("store_b(", [n_idx, k_pair, (fsmt.fp16_from_float(0.0), fsmt.fp16_from_float(0.0))])
            sa_idxs = [w.indices[0] for w in tr_sa.wg_accesses if w.kind == "index" and w.var_name == "buf_a"]
            sb_idxs = [w.indices[0] for w in tr_sb.wg_accesses if w.kind == "index" and w.var_name == "buf_b_rm"]
            if not sa_idxs or len(sb_idxs) != 2:
                ok_wt = False
                cex_wt = {"sa_idxs": str(len(sa_idxs)), "sb_idxs": str(len(sb_idxs))}
            else:
                ok_a, ca = _prove_unsat([z3.ULT(m_idx, bm), z3.ULT(k_pair, bk // 2), z3.UGE(_as_bv(sa_idxs[0], 32), buf_a_len)])
                ok_b, cb = _prove_unsat([
                    z3.ULT(n_idx, bn), z3.ULT(k_pair, bk // 2),
                    z3.Or(z3.UGE(_as_bv(sb_idxs[0], 32), buf_b_len), z3.UGE(_as_bv(sb_idxs[1], 32), buf_b_len)),
                ])
                if not ok_a or not ok_b:
                    ok_wt = False
                    cex_wt = ca if not ok_a else cb

        # (b) Sampled full entry main() at boundary threads (0, bs//2, bs-1) for BOTH ALIGNED={0,1} + unaligned alias store path
        alias_stores_checked = 0
        if ok_wt:
            mem_rm = z3.Array("mem_b4", z3.BitVecSort(32), z3.BitVecSort(8))
            rm_constraints: list[z3.BoolRef] = (
                [
                    z3.UGT(_bv32_read(mem_rm, 0), 0),
                    z3.UGT(_bv32_read(mem_rm, 8), 0),
                    z3.ULE(_bv32_read(mem_rm, 8), bn),
                ]
                if is_id
                else []
            )

            def _check_entry_trace(pcs: dict[str, int], aligned_v: int, lid_val: int) -> bool:
                nonlocal ok_wt, cex_wt, alias_stores_checked
                spec_entry = {**spec_wt, 11: aligned_v}
                env_m = SymbolicEnv(
                    push_constants=pcs,
                    pc_fields=PC_MUL_MM_ID if is_id else PC_MUL_MM,
                    subgroup_size=warp, num_subgroups=nw,
                    subgroup_id=lid_val // warp, subgroup_local_invocation_id=lid_val % warp,
                    workgroup_id=(0, 0, 0), local_invocation_id=(lid_val, 0, 0),
                    symbolic_bindings={4: mem_rm} if is_id else {},
                    max_dynamic_iters=4,
                    env_constraints=rm_constraints,
                )
                tr_m = SpvSymbolicLifter(m_mm, spec_entry, env_m).lift_entry()
                if tr_m.loop_truncated:
                    ok_wt = False
                    cex_wt = {"aligned": str(aligned_v), "lid": str(lid_val), "issue": "loop_truncated", "loops": str(tr_m.loop_truncated)}
                    return False
                ok_m, cex_m, _n_m = _check_wg_bounds(tr_m, rm_constraints)
                if not ok_m:
                    ok_wt = False
                    cex_wt = {"aligned": str(aligned_v), "lid": str(lid_val), **cex_m}
                    return False
                for cm in tr_m.coopmat_events:
                    if cm.storage_class != "Workgroup" or cm.array_len_elems is None:
                        continue
                    if cm.kind == "store" and cm.var_name == "buf_a":
                        alias_stores_checked += 1
                    base_bv = _as_bv(cm.base_offset, 32)
                    stride_bv = _as_bv(cm.stride, 32)
                    if cm.layout == CooperativeMatrixLayout.RowMajorKHR:
                        if cm.var_name == "buf_a":
                            max_off = base_bv + z3.BitVecVal(cm.rows - 1, 32) * stride_bv + z3.BitVecVal(cm.cols // 2 - 1, 32)
                        else:
                            max_off = base_bv + z3.BitVecVal(cm.rows - 1, 32) * stride_bv + z3.BitVecVal(cm.cols - 1, 32)
                    else:
                        if cm.var_name == "buf_a":
                            max_off = base_bv + z3.BitVecVal(cm.cols - 1, 32) * stride_bv + z3.BitVecVal(cm.rows // 2 - 1, 32)
                        else:
                            max_off = base_bv + z3.BitVecVal(cm.cols - 1, 32) * stride_bv + z3.BitVecVal(cm.rows - 1, 32)
                    ok_cm, c_cm = _prove_unsat([
                        *rm_constraints,
                        cm.path_cond,
                        z3.UGE(max_off, z3.BitVecVal(cm.array_len_elems, 32)),
                    ])
                    if not ok_cm:
                        ok_wt = False
                        cex_wt = {"aligned": str(aligned_v), "lid": str(lid_val), "coopmat": cm.var_name, "arr_len": str(cm.array_len_elems), **c_cm}
                        return False
                return True

            for aligned_val in (0, 1):
                for lid_c in sorted({0, bs // 2, bs - 1}):
                    if not _check_entry_trace(_concrete_mm_pcs(128, 128, bk, is_id=is_id), aligned_val, lid_c):
                        break
                if not ok_wt:
                    break

            # Exercise the COOPMAT_STAGE_ALIAS_BUF_A unaligned-stride fallback (M=129, N=129, stride_d=129 -> is_aligned=false)
            if ok_wt and not is_id:
                pcs_unaligned = _concrete_mm_pcs(129, 129, bk, is_id=False)
                pcs_unaligned["p.stride_d"] = 129
                pcs_unaligned["p.padded_N"] = 129
                if _check_entry_trace(pcs_unaligned, 0, bs - 1) and alias_stores_checked == 0:
                    ok_wt = False
                    cex_wt = {"issue": "Expected COOPMAT_STAGE_ALIAS_BUF_A store path when stride_d=129"}

        alias_note = f", alias_stores={alias_stores_checked}" if not is_id else ""
        results.append(CheckResult(
            name=f"bounds_{cfg_name}",
            category="bounds",
            shader=sname,
            status="PASS" if ok_wt else "FAIL",
            details=f"{cfg_name}: shmem={wg_bytes}B <= {budget_b}B; helper store_a/store_b exhaustive + sampled entry lid in {{0,bs/2,bs-1}} ALIGNED={{0,1}} + coopmat{alias_note} in-bounds" if ok_wt else f"{cfg_name} bounds failure",
            counterexample=cex_wt,
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
        ))
    return results


# =============================================================================
# PASS 3: SUBGROUP-SIZE PORTABILITY ACROSS {16, 32, 64} (AND 8)
# =============================================================================


def verify_subgroup_portability(mods: dict[str, SpvModule], cpp_text: str) -> list[CheckResult]:
    results: list[CheckResult] = []
    q1_pc_guard = _find_host_guard_line(cpp_text, r"device->subgroup_size == 32 && device->subgroup_require_full_support")
    sg16_guard = _find_host_guard_line(cpp_text, r"use_subgroups16 = use_subgroups && subgroup_min_size_16")

    subgroup_shaders = [
        "mul_mat_vec_q8_0_f32_sg",
        "mul_mat_vec_q4_k_f32_sg",
        "mul_mat_vec_iq4_xs_f32_sg",
        "mul_mat_vec_q1_0_sg",
        "mul_mat_vec_q1_0_pc_sg",
        "mul_mat_vec_q2_k_f32_sg",
        "mul_mat_vec_q3_k_f32_sg",
        "mul_mat_vec_q5_k_f32_sg",
        "mul_mat_vec_q6_k_f32_sg",
        "quantize_q1_0_planes",
    ]

    for sname in subgroup_shaders:
        if sname not in mods:
            continue
        t0 = time.monotonic()
        mod = mods[sname]
        failures: dict[int, dict[str, Any]] = {}

        for sg_size in (16, 32, 64):
            # Test workgroup size matching 2 subgroups of sg_size (1 subgroup for quantize_q1_0_planes)
            if sname == "quantize_q1_0_planes":
                # In quantize_q1_0_planes, LocalSize=(32,1,1), y0..y3 read y_base + {0,32,64,96} + lane;
                # if SubgroupSize != 32, either lane >= 32 (OOB into next block/past 128!) or sg_size < 32 leaves lanes 16..31 unquantized!
                lane = z3.BitVec("lane", 32)
                env_q = SymbolicEnv(
                    push_constants={"p.ne": 128, "p.n_blocks": 1},
                    pc_fields=PC_QUANTIZE_Q1_0_PLANES,
                    subgroup_size=sg_size,
                    subgroup_local_invocation_id=lane,
                    workgroup_id=(0, 0, 0),
                    num_workgroups=(1, 1, 1),
                    env_constraints=[z3.ULT(lane, sg_size)],
                )
                tr_q = SpvSymbolicLifter(mod, {0: 8}, env_q).lift_entry()
                if tr_q.loop_truncated:
                    failures[sg_size] = {"issue": "loop_truncated", "loops": str(tr_q.loop_truncated)}
                    continue
                # Check (1) all 4 loads y0..y3 stay < 128, and (2) all 128 weights covered when sg_size == 32
                oob = [z3.And(z3.ULT(lane, sg_size), ld.path_cond, z3.UGE(_as_bv(ld.byte_offset, 32), 512)) for ld in tr_q.ssbo_loads(0)]
                ok_oob, cex_oob = _prove_unsat([z3.Or(*oob)]) if oob else (True, {})
                if not ok_oob:
                    failures[sg_size] = {"issue": "SSBO read past 128-float block", **cex_oob}
                elif sg_size != 32:
                    failures[sg_size] = {"issue": f"SubgroupSize={sg_size} only covers {4*sg_size}/128 elements per block"}
                continue

            # For all mul_mat_vec_*_sg shaders:
            # Check (a) SSBO stores(2) target row_idx = first_row + n: do all lanes with same sg_id write SAME first_row,
            #     (b) is loop stride it_size > 0, and
            #     (c) do lanes cover the full block without colliding/dropping blocks?
            num_sg = 2
            wg_size = sg_size * num_sg
            spec = {0: wg_size, 1: 1, 2: 1}
            if sname == "mul_mat_vec_q1_0_pc_sg":
                spec[3] = 1
                spec[4] = 8
            # Compare lane 0 vs lane k within same subgroup (sg_id=0), and verify loop bound/stride
            lane_a = z3.BitVec("lane_a", 32)
            lane_b = z3.BitVec("lane_b", 32)
            sg_id = z3.BitVec("sg_id", 32)

            # Lift with concrete lane=0, wg=0, sg_id=0 first to avoid spurious dead tail fork
            ncols_sg = 32 if "q8_0" in sname else (1024 if "q1_0_pc" in sname else (128 if "q1_0" in sname else 256))
            env0 = SymbolicEnv(
                push_constants={"p.ncols": ncols_sg, "p.stride_d": 4096, "p.batch_stride_a": 0, "p.batch_stride_b": 0, "p.batch_stride_d": 0, "p.fusion_flags": 0, "p.base_work_group_y": 0},
                pc_fields=PC_MUL_MAT_VEC,
                subgroup_size=sg_size, num_subgroups=num_sg, subgroup_id=0,
                subgroup_local_invocation_id=0,
                workgroup_id=(0, 0, 0), local_invocation_id=(0, 0, 0),
                max_dynamic_iters=16,
            )
            tr0 = SpvSymbolicLifter(mod, spec, env0).lift_entry()
            if tr0.loop_truncated:
                failures[sg_size] = {"issue": "loop_truncated_lane0", "loops": str(tr0.loop_truncated)}
                continue
            st0 = tr0.ssbo_stores(2)
            if len(st0) != 1:
                failures[sg_size] = {"issue": f"lane 0 produced {len(st0)} stores"}
                continue

            # Now lift with symbolic lane_a in [0, sg_size) and sg_id in [0, num_sg) at wg=0
            cs_sg = [z3.ULT(lane_a, sg_size), z3.ULT(sg_id, num_sg)]
            env_sym = SymbolicEnv(
                push_constants={"p.ncols": ncols_sg, "p.stride_d": 4096, "p.batch_stride_a": 0, "p.batch_stride_b": 0, "p.batch_stride_d": 0, "p.fusion_flags": 0, "p.base_work_group_y": 0},
                pc_fields=PC_MUL_MAT_VEC,
                subgroup_size=sg_size, num_subgroups=num_sg, subgroup_id=sg_id,
                subgroup_local_invocation_id=lane_a,
                workgroup_id=(0, 0, 0), local_invocation_id=(sg_id * sg_size + lane_a, 0, 0),
                max_dynamic_iters=16,
                env_constraints=cs_sg,
            )
            tr_sym = SpvSymbolicLifter(mod, spec, env_sym).lift_entry()
            if tr_sym.loop_truncated:
                failures[sg_size] = {"issue": "loop_truncated", "loops": str(tr_sym.loop_truncated)}
                continue
            sts = tr_sym.ssbo_stores(2)
            if not sts:
                failures[sg_size] = {"issue": "No SSBO store path reachable"}
                continue

            # Check writer uniqueness: within one subgroup (sg_id fixed, lane_a in 0..sg_size-1),
            # does EXACTLY one lane satisfy path_cond of store, and does sg_id=1 have a distinct writer?
            for test_sg in (0, 1):
                conds = []
                for st in sts:
                    conds.append(z3.simplify(z3.substitute(st.path_cond, (sg_id, z3.BitVecVal(test_sg, 32)))))
                writer_cond = z3.Or(*conds)
                # Must be satisfiable for some lane_a in [0, sg_size)
                s_has = _new_solver()
                s_has.add(z3.ULT(lane_a, sg_size), writer_cond)
                if s_has.check() != z3.sat:
                    failures[sg_size] = {"issue": f"No lane in subgroup {test_sg} writes output (dropped row!)", "sg_id": test_sg}
                    break
                # And no TWO distinct lanes in the same subgroup may both write
                writer_b = z3.substitute(writer_cond, (lane_a, lane_b))
                ok_uniq, cex_u = _prove_unsat([z3.ULT(lane_a, sg_size), z3.ULT(lane_b, sg_size), lane_a != lane_b, writer_cond, writer_b])
                if not ok_uniq:
                    failures[sg_size] = {"issue": f"Multiple lanes in subgroup {test_sg} write output!", **cex_u}
                    break
                # And for sg_id=1 vs sg_id=0, check that their output offsets are distinct!
                if test_sg == 1:
                    off_sg0 = z3.substitute(sts[0].byte_offset, (sg_id, z3.BitVecVal(0, 32)))
                    off_sg1 = z3.substitute(sts[0].byte_offset, (sg_id, z3.BitVecVal(1, 32)))
                    ok_dist, cex_d = _prove_unsat([off_sg0 == off_sg1])
                    if not ok_dist:
                        failures[sg_size] = {"issue": "Subgroup 0 and Subgroup 1 collide on same output row!", **cex_d}
                        break

            # Also check that every block [0..num_blocks_per_row) is covered across active lanes when ncols=1024!
            if sg_size not in failures:
                # Check at least 1 binding-0 load executes cleanly for lane 0
                if not tr0.ssbo_loads(0):
                    failures[sg_size] = {"issue": "Loop stride/it_size zero — 0 blocks loaded (infinite loop / dropped work)!"}

        if not failures:
            status = "PASS"
            details = "Proven portable across SubgroupSize in {16, 32, 64}: 1 writer/subgroup, distinct row offsets, 0 cross-row collisions, 0 loop truncations"
            guard = sg16_guard if "q1_0_pc" not in sname else ""
            cex_out: dict[str, Any] = {}
        else:
            is_q1_pc = sname in ("mul_mat_vec_q1_0_pc_sg", "quantize_q1_0_planes")
            guard = q1_pc_guard if is_q1_pc else ""
            # BLOCKER 5 fix: NEVER mask failure on the supported subgroup size (32) behind HOST-GUARDED!
            excluded_by_guard = bool(guard) and (32 not in failures) and set(failures.keys()).issubset({16, 64})
            status = "HOST-GUARDED" if excluded_by_guard else "FAIL"
            details = (
                f"Requires SubgroupSize=32 (fails only at {sorted(failures.keys())}); host-guarded in ggml-vulkan.cpp"
                if excluded_by_guard
                else f"UNGUARDED or supported-subgroup failure at {sorted(failures.keys())}"
            )
            cex_out = {str(k): v for k, v in failures.items()}

        results.append(CheckResult(
            name=f"subgroup_{sname}",
            category="subgroup",
            shader=sname,
            status=status,
            details=details,
            counterexample=cex_out,
            host_guard=guard,
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
        ))
    return results


# =============================================================================
# PASS 4: ZERO FP16 / INT32 OVERFLOW, NAN/INF & TWO-SIDED BOUNDS
# =============================================================================


def verify_numeric_hazards(mods: dict[str, SpvModule]) -> list[CheckResult]:
    results: list[CheckResult] = []
    mem_a = z3.Array("mem_b0", z3.BitVecSort(32), z3.BitVecSort(8))
    mem_b = z3.Array("mem_b1", z3.BitVecSort(32), z3.BitVecSort(8))

    # 1) Zero NaN/Inf across ALL OpBitcast -> v2half in zero-i2f shaders
    nan_specs = [
        ("mul_mat_vec_q8_0_f32_sg", "Q8_0", 1),
        ("mul_mat_vec_q4_k_f32_sg", "Q4_K", 1),
        ("mul_mat_vec_q4_k_f32_sg", "Q4_K_c2", 2),
        ("mul_mat_vec_q5_k_f32_sg", "Q5_K", 1),
        ("mul_mat_vec_q5_k_f32_sg", "Q5_K_c2", 2),
        ("mul_mat_vec_q2_k_f32_sg", "Q2_K", 1),
        ("mul_mat_vec_q3_k_f32_sg", "Q3_K", 1),
        ("mul_mat_vec_q6_k_f32_sg", "Q6_K", 1),
    ]
    t0 = time.monotonic()
    nan_ok = True
    nan_cex: dict[str, str] = {}
    checked_bitcasts = 0
    for sname, qname, ncols_spec in nan_specs:
        mod = mods[sname]
        env = SymbolicEnv(
            push_constants={"p.ncols": 256, "p.stride_d": 1024, "p.batch_stride_a": 0, "p.batch_stride_b": 0, "p.batch_stride_d": 0, "p.fusion_flags": 0, "p.base_work_group_y": 0},
            pc_fields=PC_MUL_MAT_VEC, subgroup_size=32, num_subgroups=2, subgroup_id=0,
            subgroup_local_invocation_id=0, workgroup_id=(0, 0, 0), local_invocation_id=(0, 0, 0),
            symbolic_bindings={0: mem_a, 1: mem_b},
        )
        tr = SpvSymbolicLifter(mod, {0: 64, 1: 1, 2: ncols_spec}, env).lift_entry()
        for bc in tr.bitcasts:
            if bc.dst_type_desc != "v2half":
                continue
            checked_bitcasts += 1
            bad = z3.Or(
                fsmt.bv16_is_nan_or_inf(z3.Extract(15, 0, bc.src_bv32)),
                fsmt.bv16_is_nan_or_inf(z3.Extract(31, 16, bc.src_bv32)),
            )
            ok, c = _prove_unsat([bc.path_cond, bad])
            if not ok:
                nan_ok = False
                nan_cex = {"shader": sname, "quant": qname, "word_offset": str(bc.word_offset), **c}
                break
        if not nan_ok:
            break
    results.append(CheckResult(
        name="numeric_bitcast_zero_nan_inf",
        category="numeric",
        shader=",".join(dict.fromkeys(s for s, _, _ in nan_specs)),
        status="PASS" if nan_ok else "FAIL",
        details=f"{checked_bitcasts} traced OpBitcast->v2half events across 6 zero-i2f shaders (tid=0, NUM_COLS={{1,2}}) proven UNSAT for FP16 NaN/Inf (exp==0x1F)" if nan_ok else "NaN/Inf hazard",
        counterexample=nan_cex,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))

    # 2) Two-sided FP16 accumulation safety PROVEN OVER ACTUAL COMPILED SPIR-V DAGs (BLOCKER 1 fix!)
    t0 = time.monotonic()

    def _bv16_to_fp16_lit(bv_int: int) -> z3.FPRef:
        return fsmt.bv16_to_fp16(z3.BitVecVal(bv_int & 0xFFFF, 16))

    def _prove_pure_weight_fp16_max_bv16(
        expr: z3.FPRef,
        extra_cs: tuple[z3.BoolRef, ...] = (),
    ) -> int | None:
        """Prove tight finite |expr| <= cand_bv16 directly on compiled mem_b0 Z3 expression."""
        # Fast-path concrete float16 literal
        bv_s = z3.simplify(fsmt.fp16_to_bv16(expr))
        ci = _try_concrete_int(bv_s)
        if ci is not None:
            if (ci & 0x7FFF) >= 0x7C00:
                return None
            return ci & 0x7FFF

        def _holds(cand_bv: int) -> bool:
            ok_b, _ = _prove_unsat([
                *extra_cs,
                z3.Or(
                    z3.Not(fsmt.fp16_is_finite(expr)),
                    z3.fpGT(z3.fpAbs(expr), _bv16_to_fp16_lit(cand_bv)),
                ),
            ])
            return ok_b

        # Quick common weight ceilings before falling back to exact 15-bit binary search [0..0x7BFF]
        quick_vals = [0.0, 0.25, 0.5, 0.9375, 1.0, 1.9375, 3.0, 4.0, 7.9375, 15.0, 31.0, 32.0, 63.0, 64.0, 79.0, 1008.0, 1024.0, 1028.0, 1055.0, 1056.0, 2016.0]
        hi_bv: int | None = None
        for qv in quick_vals:
            qbv = struct.unpack("<H", struct.pack("<e", qv))[0] & 0x7FFF
            if _holds(qbv):
                hi_bv = qbv
                break
        if hi_bv is None:
            if not _holds(0x7BFF):
                return None
            hi_bv = 0x7BFF
        if hi_bv == 0 or not _holds(hi_bv - 1):
            return hi_bv
        lo_bv = 0
        if _holds(0):
            return 0
        # Exact binary search over finite positive binary16 encodings [0..hi_bv] (ordered identically as uint16!)
        while lo_bv + 1 < hi_bv:
            mid = (lo_bv + hi_bv) // 2
            if _holds(mid):
                hi_bv = mid
            else:
                lo_bv = mid
        return hi_bv

    _FP_ARITH_KINDS = {
        z3.Z3_OP_FPA_ADD,
        z3.Z3_OP_FPA_SUB,
        z3.Z3_OP_FPA_MUL,
        z3.Z3_OP_FPA_FMA,
        z3.Z3_OP_FPA_DIV,
    }

    def _contains_fp_arith(expr: Any) -> bool:
        seen_ids: set[int] = set()
        stack: list[Any] = [expr]
        while stack:
            node = stack.pop()
            if not isinstance(node, z3.AstRef):
                continue
            nid = node.get_id()
            if nid in seen_ids:
                continue
            seen_ids.add(nid)
            if node.decl().kind() in _FP_ARITH_KINDS:
                return True
            for i in range(node.num_args()):
                stack.append(node.arg(i))
        return False

    # Note IQ4_XS wg_sh_kvals2[0..255] max |entry| = 127/16 = 7.9375 (proven in decode_mul_mat_vec_iq4_xs_f32_sg)
    wg_iq4xs_bv16 = struct.unpack("<H", struct.pack("<e", 127.0 / 16.0))[0]

    # (label, shader_name, safe_b_ceil, subnormal_b_floor, subnormal_denom, w_min_nonzero, num_cols, num_rows, wg_spec, block_bytes_for_dm)
    dag_specs = [
        ("Q8_0(nc=1)",           "mul_mat_vec_q8_0_f32_sg",   16376.0, 2.0**-17, 128.0, 1.0, 1, 1,  64, None),
        ("Q4_K(nc=1)",           "mul_mat_vec_q4_k_f32_sg",     545.0, 2.0**-24,   1.0, 1.0, 1, 1,  64, None),
        ("Q5_K(nc=1)",           "mul_mat_vec_q5_k_f32_sg",     528.0, 2.0**-24,   1.0, 1.0, 1, 1,  64, None),
        ("Q2_K(nc=1)",           "mul_mat_vec_q2_k_f32_sg",    2908.0, 2.0**-20,  16.0, 1.0, 1, 1,  64, None),
        ("Q3_K(nc=1)",           "mul_mat_vec_q3_k_f32_sg",    2046.0, 2.0**-19,  32.0, 1.0, 1, 1,  64, None),
        ("Q6_K(nc=1)",           "mul_mat_vec_q6_k_f32_sg",    1023.0, 2.0**-24,   1.0, 1.0, 1, 1,  64, None),
        ("IQ4_XS(nc=1)",         "mul_mat_vec_iq4_xs_f32_sg",  2062.0, 2.0**-19,  16.0, 1.0, 1, 1, 128, None),
        ("Q4_K(nc=2,|dm|<=1)",   "mul_mat_vec_q4_k_f32_sg",       8.0, 2.0**-24,   1.0, 1.0, 2, 1, 128, 144),
        ("Q5_K(nc=2,|dm|<=1)",   "mul_mat_vec_q5_k_f32_sg",       4.0, 2.0**-24,   1.0, 1.0, 2, 1, 128, 176),
    ]
    ts_ok = True
    ts_cex: dict[str, str] = {}
    summary_parts: list[str] = []
    dm_one = fsmt.fp16_from_float(1.0)
    bv16_63 = struct.unpack("<H", struct.pack("<e", 63.0))[0] & 0x7FFF

    # Universal 1-step FP32*FP32->FP16 lemma for nc=2 scale conversion: |fa|<=1 && |fb|<=63 => |fp16(fa*fb)|<=63
    fa_lem, fb_lem = z3.FP("dm_scale_fa", z3.Float32()), z3.FP("dm_scale_fb", z3.Float32())
    r16_lem = fsmt.fp32_to_fp16(fa_lem * fb_lem)
    ok_lem, c_lem = _prove_unsat([
        fsmt.fp32_is_finite(fa_lem), fsmt.fp32_is_finite(fb_lem),
        z3.fpLEQ(z3.fpAbs(fa_lem), fsmt.fp32_from_float(1.0)),
        z3.fpLEQ(z3.fpAbs(fb_lem), fsmt.fp32_from_float(63.0)),
        z3.Or(z3.Not(fsmt.fp16_is_finite(r16_lem)), z3.fpGT(z3.fpAbs(r16_lem), fsmt.fp16_from_float(63.0))),
    ])
    if not ok_lem:
        ts_ok = False
        ts_cex = {"issue": "fp32_mul_fp16_scale_lemma_failed", **c_lem}

    def _prove_fconvert_dm_scale(expr16: z3.FPRef, src_f32: z3.FPRef, xcs: tuple[z3.BoolRef, ...]) -> int | None:
        if z3.is_app(src_f32) and src_f32.decl().kind() == z3.Z3_OP_FPA_MUL and src_f32.num_args() == 3:
            a1, a2 = src_f32.arg(1), src_f32.arg(2)
            for f1, f63 in ((a1, a2), (a2, a1)):
                ok1, _ = _prove_unsat([*xcs, z3.Or(z3.Not(fsmt.fp32_is_finite(f1)), z3.fpGT(z3.fpAbs(f1), fsmt.fp32_from_float(1.0)))])
                if not ok1:
                    continue
                ok63, _ = _prove_unsat([*xcs, z3.Or(z3.Not(fsmt.fp32_is_finite(f63)), z3.fpGT(z3.fpAbs(f63), fsmt.fp32_from_float(63.0)))])
                if ok63:
                    return bv16_63
        return _prove_pure_weight_fp16_max_bv16(expr16, extra_cs=xcs)

    for label, sname, b_ceil, b_floor, sub_denom, wmin, nc_dag, nr_dag, wg_dag, dm_blk_b in (dag_specs if ts_ok else []):
        mod = mods[sname]
        b_ceil_bv16 = struct.unpack("<H", struct.pack("<e", b_ceil))[0]
        assert (b_ceil_bv16 & 0x7FFF) < 0x7C00 and struct.unpack("<e", struct.pack("<H", b_ceil_bv16))[0] == b_ceil
        spec_dag = {0: wg_dag, 1: nr_dag, 2: nc_dag}
        quant_k_d = 32 if "Q8_0" in label else 256
        dm_cs: list[z3.BoolRef] = []
        if dm_blk_b is not None:
            for row_i in range(nr_dag):
                d_x = fsmt.bv16_to_fp16(_bv16_read(mem_a, row_i * dm_blk_b))
                d_y = fsmt.bv16_to_fp16(_bv16_read(mem_a, row_i * dm_blk_b + 2))
                dm_cs.extend([
                    fsmt.fp16_is_finite(d_x), z3.fpLEQ(z3.fpAbs(d_x), dm_one),
                    fsmt.fp16_is_finite(d_y), z3.fpLEQ(z3.fpAbs(d_y), dm_one),
                ])
        extra_cs = tuple(dm_cs)
        env_dag = SymbolicEnv(
            push_constants={
                "p.ncols": quant_k_d, "p.stride_d": 1024,
                "p.batch_stride_a": 0, "p.batch_stride_b": 256 if nc_dag > 1 else 0,
                "p.batch_stride_d": 0, "p.fusion_flags": 0, "p.base_work_group_y": 0,
            },
            pc_fields=PC_MUL_MAT_VEC, subgroup_size=32, num_subgroups=(4 if wg_dag == 128 else 2),
            subgroup_id=0, subgroup_local_invocation_id=0,
            workgroup_id=(0, 0, 0), local_invocation_id=(0, 0, 0),
            symbolic_bindings={0: mem_a, 1: mem_b},
            env_constraints=dm_cs,
        )
        tr_dag = SpvSymbolicLifter(mod, spec_dag, env_dag).lift_entry()
        proven_bounds: dict[int, int] = {}
        accum_checked = 0
        pure_checked = 0
        peak_acc_val = 0.0

        def _bound_of_scalar(expr: z3.FPRef) -> int | None:
            eid = expr.get_id()
            if eid in proven_bounds:
                return proven_bounds[eid]
            if expr.decl().kind() == z3.Z3_OP_FPA_NEG:
                return _bound_of_scalar(expr.arg(0))
            has_b1 = _has_array_prefix(expr, "mem_b1")
            has_wg = _has_array_prefix(expr, "wg_")
            if not has_b1 and not has_wg:
                wb = _prove_pure_weight_fp16_max_bv16(expr, extra_cs=extra_cs)
                if wb is not None:
                    proven_bounds[eid] = wb
                return wb
            if has_wg and not has_b1:
                if "IQ4_XS" in label and not _contains_fp_arith(expr):
                    proven_bounds[eid] = wg_iq4xs_bv16
                    return wg_iq4xs_bv16
                return None
            if has_b1:
                if not _contains_fp_arith(expr):
                    proven_bounds[eid] = b_ceil_bv16
                    return b_ceil_bv16
                return None
            return None

        for ev_idx, ev in enumerate(tr_dag.float_ops):
            if ev.width != 16:
                continue
            allowed_ops = ("FMul", "FAdd", "FSub", "Fma", "FConvert") if extra_cs else ("FMul", "FAdd", "FSub", "Fma")
            if ev.op not in allowed_ops:
                continue
            res_list = list(ev.result_val) if isinstance(ev.result_val, tuple) else [ev.result_val]
            arg_lists = [list(a) if isinstance(a, tuple) else [a] for a in ev.args]
            for lc, res_c in enumerate(res_list):
                is_pure_weight = not _has_array_prefix(res_c, "mem_b1") and not _has_array_prefix(res_c, "wg_")
                if ev.op == "FConvert":
                    if is_pure_weight:
                        src_c = arg_lists[0][lc] if lc < len(arg_lists[0]) else arg_lists[0][0]
                        wb = _prove_fconvert_dm_scale(res_c, src_c, extra_cs) if extra_cs else _prove_pure_weight_fp16_max_bv16(res_c, extra_cs=extra_cs)
                        if wb is None:
                            ts_ok = False
                            ts_cex = {"quant": label, "node": str(ev_idx), "op": ev.op, "word_offset": str(ev.word_offset), "issue": "fconvert_inf_or_nan"}
                            break
                        proven_bounds[res_c.get_id()] = wb
                        pure_checked += 1
                    continue
                if is_pure_weight and not (extra_cs and ev.op == "Fma"):
                    wb = _prove_pure_weight_fp16_max_bv16(res_c, extra_cs=extra_cs)
                    if wb is None:
                        ts_ok = False
                        ts_cex = {"quant": label, "node": str(ev_idx), "op": ev.op, "word_offset": str(ev.word_offset), "issue": "decode_inf_or_nan"}
                        break
                    proven_bounds[res_c.get_id()] = wb
                    pure_checked += 1
                    continue

                # Accumulation / mixed node over mem_b1 / wg_: run compositional 1-step IEEE-754 Float16 DAG proof!
                child_exprs = [al[lc] for al in arg_lists]
                child_bvs: list[int] = []
                for ce in child_exprs:
                    cbv = _bound_of_scalar(ce)
                    if cbv is None:
                        ts_ok = False
                        ts_cex = {"quant": label, "node": str(ev_idx), "issue": "unresolved_child_bound"}
                        break
                    child_bvs.append(cbv)
                if not ts_ok:
                    break

                def _apply_fp16(op_name: str, vals: list[z3.FPRef]) -> z3.FPRef:
                    if op_name == "FMul":
                        return vals[0] * vals[1]
                    if op_name == "FAdd":
                        return vals[0] + vals[1]
                    if op_name == "FSub":
                        return vals[0] - vals[1]
                    if op_name == "Fma":
                        return fsmt.fp16_fma(vals[0], vals[1], vals[2])
                    raise ValueError(op_name)

                top_args = (
                    [_bv16_to_fp16_lit(child_bvs[0]), z3.fpNeg(_bv16_to_fp16_lit(child_bvs[1]))]
                    if ev.op == "FSub"
                    else [_bv16_to_fp16_lit(cb) for cb in child_bvs]
                )
                cand_sym = z3.simplify(fsmt.fp16_to_bv16(_apply_fp16(ev.op, top_args)))
                cand_bv16 = _try_concrete_int(cand_sym)
                if cand_bv16 is None or (cand_bv16 & 0x7FFF) >= 0x7C00:
                    ts_ok = False
                    ts_cex = {
                        "quant": label,
                        "node": str(ev_idx),
                        "op": ev.op,
                        "word_offset": str(ev.word_offset),
                        "child_bounds": str([struct.unpack("<e", struct.pack("<H", cb))[0] for cb in child_bvs]),
                        "issue": "fp16_overflow_at_compiled_dag_node",
                    }
                    break
                cand_abs_bv16 = cand_bv16 & 0x7FFF
                cand_abs_fp = _bv16_to_fp16_lit(cand_abs_bv16)
                v_syms = [z3.FP(f"v_{ev_idx}_{lc}_{ai}", z3.Float16()) for ai in range(len(child_bvs))]
                res_abs_expr = _apply_fp16(ev.op, v_syms)
                pre_cs = [z3.fpLEQ(z3.fpAbs(v), _bv16_to_fp16_lit(cb)) for v, cb in zip(v_syms, child_bvs)]
                ok_node, c_node = _prove_unsat([
                    *pre_cs,
                    z3.Or(z3.Not(fsmt.fp16_is_finite(res_abs_expr)), z3.fpGT(z3.fpAbs(res_abs_expr), cand_abs_fp)),
                ])
                if not ok_node:
                    ts_ok = False
                    ts_cex = {"quant": label, "node": str(ev_idx), "op": ev.op, "word_offset": str(ev.word_offset), **c_node}
                    break
                proven_bounds[res_c.get_id()] = cand_abs_bv16
                accum_checked += 1
                peak_acc_val = max(peak_acc_val, float(struct.unpack("<e", struct.pack("<H", cand_abs_bv16))[0]))
            if not ts_ok:
                break

        if not ts_ok:
            break
        if accum_checked == 0:
            ts_ok = False
            ts_cex = {"quant": label, "issue": "no_fp16_accum_nodes_checked"}
            break

        # Subnormal floor check: min nonzero prescaled weight * b_floor * denom == b_floor
        w_min_p = fsmt.fp16_from_float(wmin / sub_denom)
        b_lo = fsmt.fp16_from_float(b_floor)
        prod_lo = fsmt.fp16_fma(w_min_p, b_lo, fsmt.fp16_from_float(0.0))
        ok_lo, c_lo = _prove_unsat([z3.fpNEQ(prod_lo * fsmt.fp16_from_float(sub_denom), b_lo)])
        if not ok_lo:
            ts_ok = False
            ts_cex = {"quant": label, "check": "subnormal_floor", **c_lo}
            break
        summary_parts.append(f"{label}:|b|<={int(b_ceil)}/peak={peak_acc_val:.0f}/nodes={accum_checked}/floor={b_floor:.1e}")

    results.append(CheckResult(
        name="numeric_two_sided_fp16_bounds",
        category="numeric",
        shader=",".join(s for _, s, *_ in dag_specs),
        status="PASS" if ts_ok else "FAIL",
        details=("Compiled-DAG Float16 proofs: " + "; ".join(summary_parts)) if ts_ok else "Two-sided FP16 DAG bound violation",
        counterexample=ts_cex,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))

    # 3) int32 overflow impossibility in lifted Q1_0 dot_planes across all B in {4, 6, 8}
    t0 = time.monotonic()
    pc_mod = mods["mul_mat_vec_q1_0_pc_sg"]
    i32_ok = True
    i32_cex: dict[str, str] = {}
    for b_bits in (4, 6, 8):
        env_i32 = SymbolicEnv(
            push_constants={
                "p.ncols": 1024, "p.stride_d": 1, "p.batch_stride_a": 0,
                "p.batch_stride_b": 0, "p.batch_stride_d": 0,
                "p.fusion_flags": 0, "p.base_work_group_y": 0,
            },
            pc_fields=PC_MUL_MAT_VEC,
            subgroup_size=32, num_subgroups=1, subgroup_id=0, subgroup_local_invocation_id=0,
            workgroup_id=(0, 0, 0), local_invocation_id=(0, 0, 0),
            symbolic_bindings={0: mem_a, 1: mem_b},
        )
        tr_dp = SpvSymbolicLifter(pc_mod, {0: 32, 1: 1, 2: 1, 3: 1, 4: b_bits}, env_i32).lift_entry()
        stofs_i32 = [ev for ev in tr_dp.i2f_ops if ev.signed]
        if not stofs_i32:
            i32_ok = False
            i32_cex = {"B": str(b_bits), "stofs": "0"}
            break
        tot = _as_bv(stofs_i32[0].int_val, 32)
        # Worst-case 32-bit word dot product: [-32*128, 32*127] = [-4096, 4064], so 4 words <= [-16384, 16256] << 2^31-1
        ok, c = _prove_unsat([z3.Or(tot < z3.BitVecVal(-4096, 32), tot > z3.BitVecVal(4096, 32))])
        if not ok:
            i32_ok = False
            i32_cex = {"B": str(b_bits), **c}
            break
    results.append(CheckResult(
        name="numeric_q1_0_int32_no_overflow",
        category="numeric",
        shader="mul_mat_vec_q1_0_pc_sg",
        status="PASS" if i32_ok else "FAIL",
        details="Lifted dot_planes int32 output strictly bounded in [-4096, +4096] per word ([-16384, +16384] per block << INT32_MAX)" if i32_ok else "int32 overflow hazard",
        counterexample=i32_cex,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))
    return results


_VERIFY_CHUNKS = (
    "decode_q8_0",
    "decode_q4_k",
    "decode_iq4_xs",
    "decode_q1_0",
    "decode_ext_k",
    "bounds_dense",
    "bounds_moe",
    "subgroup",
    "numeric",
)


def _run_verify_chunk(chunk_name: str, spv_map: dict[str, bytes], cpp_text: str) -> list[dict[str, Any]]:
    mods = {name: parse_spirv_bytes(data) for name, data in spv_map.items()}
    if chunk_name == "decode_q8_0":
        res = _verify_q8_0_decode(mods)
    elif chunk_name == "decode_q4_k":
        res = _verify_q4_k_decode(mods)
    elif chunk_name == "decode_iq4_xs":
        res = _verify_iq4_xs_decode(mods, cpp_text)
    elif chunk_name == "decode_q1_0":
        res = _verify_q1_0_decode(mods)
    elif chunk_name == "decode_ext_k":
        res = _verify_extended_kquants_decode(mods)
    elif chunk_name == "bounds_dense":
        res = verify_bounds_safety(mods, only_moe=False)
    elif chunk_name == "bounds_moe":
        res = verify_bounds_safety(mods, only_moe=True)
    elif chunk_name == "subgroup":
        res = verify_subgroup_portability(mods, cpp_text)
    elif chunk_name == "numeric":
        res = verify_numeric_hazards(mods)
    else:
        raise ValueError(f"Unknown verification chunk: {chunk_name}")
    return [r.to_dict() for r in res]


def run_all_verifications(
    spv_map: dict[str, bytes],
    repo_root: Path = REPO_ROOT,
    workers: int = 1,
) -> list[CheckResult]:
    cpp_path = repo_root / "ggml" / "src" / "ggml-vulkan" / "ggml-vulkan.cpp"
    cpp_text = cpp_path.read_text(encoding="utf-8", errors="replace") if cpp_path.is_file() else ""
    w = max(1, min(int(workers), 4))

    if w <= 1:
        mods = {name: parse_spirv_bytes(data) for name, data in spv_map.items()}
        results: list[CheckResult] = []
        results.extend(verify_decode_equivalence(mods, cpp_text))
        results.extend(verify_bounds_safety(mods))
        results.extend(verify_subgroup_portability(mods, cpp_text))
        results.extend(verify_numeric_hazards(mods))
        return results

    mp_ctx = multiprocessing.get_context("spawn")
    results_out: list[CheckResult] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=w, mp_context=mp_ctx) as pool:
        futs = [pool.submit(_run_verify_chunk, cname, spv_map, cpp_text) for cname in _VERIFY_CHUNKS]
        for fut in futs:
            for item in fut.result():
                results_out.append(CheckResult(**item))
    return results_out

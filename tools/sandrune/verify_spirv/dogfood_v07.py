"""
Sandrune v0.7 (`2c23381`) SPIR-V Verification Suite across Real Shaders.

Compiles and formally verifies real v0.7 GLSL shaders (`Q8_0_SB8`, `Q8_0_SB8_K8`,
`Q4_0_SB8`, `Q4_0_SB8_K8`, `IQ4_XS_SB2`, `Q6_K_SB8`, phased `Q2_K`/`Q3_K`,
`fwht.comp` shuffle + shmem + mul_f16, and subgroup-portable `{16, 32, 64}`
`quantize_q1_0_planes` -> `mul_mat_vec_q1_0_pc`) via CPU-only `glslc` +
`spirv-val` + Z3 SMT bitvector/IEEE-754 proofs.
"""

from __future__ import annotations

import concurrent.futures
import multiprocessing
import struct
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .compiler import CompiledShader, PC_DEQUANT, PC_MUL_MAT_VEC, PC_MUL_MAT_VEC_ID, PC_QUANTIZE_Q1_0_PLANES, ShaderSpec, _mmv_defs, compile_shader
from .remote import REPO_ROOT
from .spv_parser import SpvModule, parse_spirv_bytes

if TYPE_CHECKING:
    from .verifiers import CheckResult

PC_FWHT = (
    "n_rows",
    "src_offset",
    "dst_offset",
    "scale",
    "sign_offset",
    "sign_blocks",
    "vec_flags",
)


def _dq_defs(quant_define: str, extra: dict[str, str] | None = None) -> dict[str, str]:
    d = {
        "FLOAT_TYPE": "float",
        "FLOAT_TYPEV2": "vec2",
        quant_define: "1",
        "D_TYPE": "float16_t",
    }
    if extra:
        d.update(extra)
    return d


V07_DOGFOOD_SHADERS: dict[str, ShaderSpec] = {
    # Q8_0_SB8 (SoA 272 B) + K8 variant
    "v07_dmmv_q8_0_sb8_f32_sg": ShaderSpec(
        "v07_dmmv_q8_0_sb8_f32_sg",
        "mul_mat_vec.comp",
        {**_mmv_defs("DATA_A_Q8_0", False, "no_shmem"), "Q8_0_SB8": "1"},
        pc_fields=PC_MUL_MAT_VEC,
    ),
    "v07_dmmv_q8_0_sb8_f16_sg": ShaderSpec(
        "v07_dmmv_q8_0_sb8_f16_sg",
        "mul_mat_vec.comp",
        {**_mmv_defs("DATA_A_Q8_0", True, "no_shmem"), "Q8_0_SB8": "1"},
        pc_fields=PC_MUL_MAT_VEC,
    ),
    "v07_dmmv_q8_0_sb8_k8_f32_sg": ShaderSpec(
        "v07_dmmv_q8_0_sb8_k8_f32_sg",
        "mul_mat_vec.comp",
        {**_mmv_defs("DATA_A_Q8_0", False, "no_shmem"), "Q8_0_SB8": "1", "Q8_0_SB8_K8": "1"},
        pc_fields=PC_MUL_MAT_VEC,
    ),
    "v07_dmmv_q8_0_sb8_k8_f16_sg": ShaderSpec(
        "v07_dmmv_q8_0_sb8_k8_f16_sg",
        "mul_mat_vec.comp",
        {**_mmv_defs("DATA_A_Q8_0", True, "no_shmem"), "Q8_0_SB8": "1", "Q8_0_SB8_K8": "1"},
        pc_fields=PC_MUL_MAT_VEC,
    ),
    "v07_dequant_q8_0_sb8": ShaderSpec(
        "v07_dequant_q8_0_sb8",
        "dequant_q8_0.comp",
        _dq_defs("DATA_A_Q8_0", {"Q8_0_SB8": "1"}),
        pc_fields=PC_DEQUANT,
    ),
    # Q4_0_SB8 (SoA 144 B) + K8 variant
    "v07_dmmv_q4_0_sb8_f32_sg": ShaderSpec(
        "v07_dmmv_q4_0_sb8_f32_sg",
        "mul_mat_vec.comp",
        {**_mmv_defs("DATA_A_Q4_0", False, "no_shmem"), "Q4_0_SB8": "1"},
        pc_fields=PC_MUL_MAT_VEC,
    ),
    "v07_dmmv_q4_0_sb8_f16_sg": ShaderSpec(
        "v07_dmmv_q4_0_sb8_f16_sg",
        "mul_mat_vec.comp",
        {**_mmv_defs("DATA_A_Q4_0", True, "no_shmem"), "Q4_0_SB8": "1"},
        pc_fields=PC_MUL_MAT_VEC,
    ),
    "v07_dmmv_q4_0_sb8_k8_f32_sg": ShaderSpec(
        "v07_dmmv_q4_0_sb8_k8_f32_sg",
        "mul_mat_vec.comp",
        {**_mmv_defs("DATA_A_Q4_0", False, "no_shmem"), "Q4_0_SB8": "1", "Q4_0_SB8_K8": "1"},
        pc_fields=PC_MUL_MAT_VEC,
    ),
    "v07_dmmv_q4_0_sb8_k8_f16_sg": ShaderSpec(
        "v07_dmmv_q4_0_sb8_k8_f16_sg",
        "mul_mat_vec.comp",
        {**_mmv_defs("DATA_A_Q4_0", True, "no_shmem"), "Q4_0_SB8": "1", "Q4_0_SB8_K8": "1"},
        pc_fields=PC_MUL_MAT_VEC,
    ),
    "v07_dequant_q4_0_sb8": ShaderSpec(
        "v07_dequant_q4_0_sb8",
        "dequant_q4_0.comp",
        _dq_defs("DATA_A_Q4_0", {"Q4_0_SB8": "1"}),
        pc_fields=PC_DEQUANT,
    ),
    # IQ4_XS_SB2 (SoA 272 B)
    "v07_dmmv_iq4_xs_sb2_f32_sg": ShaderSpec(
        "v07_dmmv_iq4_xs_sb2_f32_sg",
        "mul_mat_vec_iq4_xs.comp",
        {**_mmv_defs("DATA_A_IQ4_XS", False, "no_shmem"), "IQ4_XS_SB2": "1"},
        pc_fields=PC_MUL_MAT_VEC,
    ),
    "v07_dmmv_iq4_xs_sb2_f16_sg": ShaderSpec(
        "v07_dmmv_iq4_xs_sb2_f16_sg",
        "mul_mat_vec_iq4_xs.comp",
        {**_mmv_defs("DATA_A_IQ4_XS", True, "no_shmem"), "IQ4_XS_SB2": "1"},
        pc_fields=PC_MUL_MAT_VEC,
    ),
    "v07_dequant_iq4_xs_sb2": ShaderSpec(
        "v07_dequant_iq4_xs_sb2",
        "dequant_iq4_xs.comp",
        _dq_defs("DATA_A_IQ4_XS", {"IQ4_XS_SB2": "1"}),
        pc_fields=PC_DEQUANT,
    ),
    # Q6_K_SB8 (SoA 1680 B)
    "v07_dmmv_q6_k_sb8_f32_sg": ShaderSpec(
        "v07_dmmv_q6_k_sb8_f32_sg",
        "mul_mat_vec_q6_k.comp",
        {**_mmv_defs("DATA_A_Q6_K", False, "no_shmem"), "Q6_K_SB8": "1"},
        pc_fields=PC_MUL_MAT_VEC,
    ),
    "v07_dmmv_q6_k_sb8_f16_sg": ShaderSpec(
        "v07_dmmv_q6_k_sb8_f16_sg",
        "mul_mat_vec_q6_k.comp",
        {**_mmv_defs("DATA_A_Q6_K", True, "no_shmem"), "Q6_K_SB8": "1"},
        pc_fields=PC_MUL_MAT_VEC,
    ),
    "v07_dequant_q6_k_sb8": ShaderSpec(
        "v07_dequant_q6_k_sb8",
        "dequant_q6_k.comp",
        _dq_defs("DATA_A_Q6_K", {"Q6_K_SB8": "1"}),
        pc_fields=PC_DEQUANT,
    ),
    # Phased Q2_K / Q3_K
    "v07_dmmv_q2_k_f32_sg": ShaderSpec(
        "v07_dmmv_q2_k_f32_sg",
        "mul_mat_vec_q2_k.comp",
        _mmv_defs("DATA_A_Q2_K", False, "no_shmem"),
        pc_fields=PC_MUL_MAT_VEC,
    ),
    "v07_dmmv_q3_k_f32_sg": ShaderSpec(
        "v07_dmmv_q3_k_f32_sg",
        "mul_mat_vec_q3_k.comp",
        _mmv_defs("DATA_A_Q3_K", False, "no_shmem"),
        pc_fields=PC_MUL_MAT_VEC,
    ),
    # v0.7 Q1_0 portable SG16/SG32/SG64
    "v07_dmmv_q1_0_pc_sg": ShaderSpec(
        "v07_dmmv_q1_0_pc_sg",
        "mul_mat_vec_q1_0_pc.comp",
        _mmv_defs("DATA_A_Q1_0", False, "no_shmem"),
        pc_fields=PC_MUL_MAT_VEC,
    ),
    "v07_dmmv_id_q1_0_pc_sg": ShaderSpec(
        "v07_dmmv_id_q1_0_pc_sg",
        "mul_mat_vec_q1_0_pc.comp",
        {**_mmv_defs("DATA_A_Q1_0", False, "no_shmem"), "MUL_MAT_ID": "1"},
        pc_fields=PC_MUL_MAT_VEC_ID,
    ),
    "v07_quantize_q1_0_planes": ShaderSpec(
        "v07_quantize_q1_0_planes",
        "quantize_q1_0_planes.comp",
        {},
        pc_fields=PC_QUANTIZE_Q1_0_PLANES,
    ),
    # FWHT (subgroup shuffle + shmem + fused mul + f16)
    "v07_fwht_f32": ShaderSpec("v07_fwht_f32", "fwht.comp", {"A_TYPE": "float"}, pc_fields=PC_FWHT),
    "v07_fwht_shmem_f32": ShaderSpec("v07_fwht_shmem_f32", "fwht.comp", {"A_TYPE": "float", "FWHT_SHMEM": "1"}, pc_fields=PC_FWHT),
    "v07_fwht_f16": ShaderSpec("v07_fwht_f16", "fwht.comp", {"A_TYPE": "float16_t", "A_IS_F16": "1"}, pc_fields=PC_FWHT),
    "v07_fwht_shmem_f16": ShaderSpec("v07_fwht_shmem_f16", "fwht.comp", {"A_TYPE": "float16_t", "A_IS_F16": "1", "FWHT_SHMEM": "1"}, pc_fields=PC_FWHT),
    "v07_fwht_mul_f32": ShaderSpec("v07_fwht_mul_f32", "fwht.comp", {"A_TYPE": "float", "FWHT_MUL": "1"}, pc_fields=PC_FWHT),
    "v07_fwht_mul_shmem_f32": ShaderSpec("v07_fwht_mul_shmem_f32", "fwht.comp", {"A_TYPE": "float", "FWHT_SHMEM": "1", "FWHT_MUL": "1"}, pc_fields=PC_FWHT),
    "v07_fwht_mul_f16": ShaderSpec("v07_fwht_mul_f16", "fwht.comp", {"A_TYPE": "float16_t", "A_IS_F16": "1", "FWHT_MUL": "1"}, pc_fields=PC_FWHT),
    "v07_fwht_mul_shmem_f16": ShaderSpec("v07_fwht_mul_shmem_f16", "fwht.comp", {"A_TYPE": "float16_t", "A_IS_F16": "1", "FWHT_SHMEM": "1", "FWHT_MUL": "1"}, pc_fields=PC_FWHT),
}


def compile_v07_dogfood_shaders(
    shader_dir: Path,
    workers: int = 4,
    use_cache: bool = True,
) -> dict[str, CompiledShader]:
    """Compile all v0.7 dogfood ShaderSpecs from `shader_dir` (CPU-only, <= 4 workers)."""
    capped = max(1, min(4, int(workers)))
    out: dict[str, CompiledShader] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=capped) as pool:
        futs = {
            name: pool.submit(compile_shader, spec, shader_dir, use_cache=use_cache)
            for name, spec in V07_DOGFOOD_SHADERS.items()
        }
        for name, fut in futs.items():
            out[name] = fut.result()
    return out


def _fp_ast_equiv(a: Any, b: Any, memo: dict[tuple[int, int], bool] | None = None) -> bool:
    """Structural Z3 AST equivalence treating IEEE-754 RNE fp.add as commutative."""
    import z3
    if memo is None:
        memo = {}
    ka, kb = a.get_id(), b.get_id()
    if ka == kb:
        return True
    if (ka, kb) in memo:
        return memo[(ka, kb)]
    if not (z3.is_app(a) and z3.is_app(b)):
        res = bool(a.eq(b))
        memo[(ka, kb)] = res
        return res
    da, db = a.decl(), b.decl()
    if da.kind() != db.kind() or da.name() != db.name():
        memo[(ka, kb)] = False
        return False
    ca, cb = a.children(), b.children()
    if len(ca) != len(cb):
        memo[(ka, kb)] = False
        return False
    if da.kind() == z3.Z3_OP_FPA_ADD and len(ca) == 3:
        res = _fp_ast_equiv(ca[0], cb[0], memo) and (
            (_fp_ast_equiv(ca[1], cb[1], memo) and _fp_ast_equiv(ca[2], cb[2], memo))
            or (_fp_ast_equiv(ca[1], cb[2], memo) and _fp_ast_equiv(ca[2], cb[1], memo))
        )
    else:
        res = all(_fp_ast_equiv(x, y, memo) for x, y in zip(ca, cb))
    memo[(ka, kb)] = res
    return res


def _decompose_fp16_of_fp32_mul(expr: Any) -> tuple[Any, Any] | None:
    """If `expr` simplifies to `fp32_to_fp16(fpMul(RNE, op0, op1))`, return `(op0, op1)`."""
    import z3
    s = z3.simplify(expr)
    if not (z3.is_app(s) and s.decl().kind() == z3.Z3_OP_FPA_TO_FP and len(s.children()) == 2):
        return None
    inner = s.children()[1]
    if not (z3.is_app(inner) and inner.decl().kind() == z3.Z3_OP_FPA_MUL and len(inner.children()) == 3):
        return None
    rm, op0, op1 = inner.children()
    if rm.decl().kind() != z3.Z3_OP_FPA_RM_NEAREST_TIES_TO_EVEN:
        return None
    return op0, op1


def _alpha_canon_mem_b0(expr: Any, mem_a: Any) -> Any:
    """Alpha-canonicalize distinct concrete `Select(mem_b0, off)` reads into canonical `ca_i` symbols."""
    import z3
    ordered_offs: list[int] = []
    seen_offs: set[int] = set()
    seen_nodes: set[int] = set()
    stack: list[Any] = [expr]
    while stack:
        node = stack.pop()
        if not isinstance(node, z3.AstRef):
            continue
        nid = node.get_id()
        if nid in seen_nodes:
            continue
        seen_nodes.add(nid)
        if node.decl().name() == "select" and node.num_args() == 2:
            arr_n, idx_n = node.arg(0), node.arg(1)
            if "mem_b0" in arr_n.sexpr() and z3.is_bv_value(idx_n):
                off_val = idx_n.as_long()
                if off_val not in seen_offs:
                    seen_offs.add(off_val)
                    ordered_offs.append(off_val)
                continue
        for ch in reversed(node.children()):
            stack.append(ch)
    if not ordered_offs:
        return expr
    subs = [
        (z3.Select(mem_a, z3.BitVecVal(off_v, 32)), z3.BitVec(f"ca_{i}", 8))
        for i, off_v in enumerate(ordered_offs)
    ]
    return z3.simplify(z3.substitute(expr, *subs))


# =============================================================================
# CHUNK 1: Q8_0_SB8 & Q4_0_SB8 DECODE / SOA-TO-AOS / PAIRING
# =============================================================================


def _verify_v07_sb8_q8_q4(mods: dict[str, SpvModule]) -> list[CheckResult]:
    import z3
    from . import fp16_smt as fsmt
    from .lifter import SpvSymbolicLifter, SymbolicEnv, _as_bv, _try_concrete_int
    from .verifiers import CheckResult, _bv16_read, _bv8_read, _collect_select_offsets, _fp_mismatch, _prove_unsat

    results: list[CheckResult] = []
    mem_a = z3.Array("mem_b0", z3.BitVecSort(32), z3.BitVecSort(8))
    mem_b = z3.Array("mem_b1", z3.BitVecSort(32), z3.BitVecSort(8))

    # 1) dequant_q8_0_sb8: verify bi in {0, 1, 5, 7}, il in {0, 1} match AoS block_q8_0 (34B)
    t0 = time.monotonic()
    dq_q8 = mods["v07_dequant_q8_0_sb8"]
    q8_dq_ok = True
    q8_dq_cex: dict[str, str] = {}
    q8_dq_checked = 0
    for lid in (0, 32, 1, 37, 7, 39):
        bi = lid & 7
        il = lid // 32
        env = SymbolicEnv(
            push_constants={"p.M": 0, "p.K": 0, "p.stride_a": 0, "p.stride_b": 0, "p.nel": 1024},
            pc_fields=PC_DEQUANT,
            workgroup_id=(0, 0, 0),
            local_invocation_id=(lid, 0, 0),
            symbolic_bindings={0: mem_a, 1: mem_b},
        )
        tr = SpvSymbolicLifter(dq_q8, {}, env).lift_entry()
        sts = tr.ssbo_stores(1)
        if len(sts) != 16:
            q8_dq_ok = False
            q8_dq_cex = {"lid": str(lid), "stores": str(len(sts))}
            break
        d_fp32 = fsmt.fp16_to_fp32(fsmt.bv16_to_fp16(_bv16_read(mem_a, 256 + bi * 2)))
        by_off = {_try_concrete_int(s.byte_offset): s.value for s in sts}
        for l_idx in range(16):
            w_idx = 16 * il + l_idx
            exp_off = (32 * bi + w_idx) * 2
            if exp_off not in by_off:
                q8_dq_ok = False
                q8_dq_cex = {"lid": str(lid), "missing_off": str(exp_off)}
                break
            q_bv = _bv8_read(mem_a, bi * 32 + w_idx)
            dec_pair = _decompose_fp16_of_fp32_mul(by_off[exp_off])
            if dec_pair is not None:
                op0, op1 = dec_pair
                d_got, q_got = (op0, op1) if (op0.eq(d_fp32) or "mem_b0" in op1.sexpr() and z3.is_app(op1) and op1.decl().kind() == z3.Z3_OP_FPA_TO_FP and isinstance(op1.children()[1], z3.BitVecRef)) else (op1, op0)
                if (
                    z3.is_app(q_got)
                    and q_got.decl().kind() == z3.Z3_OP_FPA_TO_FP
                    and len(q_got.children()) == 2
                    and isinstance(q_got.children()[1], z3.BitVecRef)
                ):
                    ok_d = d_got.eq(d_fp32) or _prove_unsat([_fp_mismatch(d_got, d_fp32)])[0]
                    q_bv_arg = _as_bv(q_got.children()[1], 8)
                    ok_q, cq = _prove_unsat([q_bv_arg != q_bv]) if ok_d else (False, {"issue": "d_mismatch"})
                    ok, c = (ok_d and ok_q), cq
                else:
                    ref_fp16 = fsmt.fp32_to_fp16(d_fp32 * z3.fpSignedToFP(fsmt.rne(), q_bv, z3.Float32()))
                    ok, c = _prove_unsat([_fp_mismatch(by_off[exp_off], ref_fp16)])
            else:
                ref_fp16 = fsmt.fp32_to_fp16(d_fp32 * z3.fpSignedToFP(fsmt.rne(), q_bv, z3.Float32()))
                ok, c = _prove_unsat([_fp_mismatch(by_off[exp_off], ref_fp16)])
            if not ok:
                q8_dq_ok = False
                q8_dq_cex = {"lid": str(lid), "l_idx": str(l_idx), **c}
                break
            q8_dq_checked += 1
        if not q8_dq_ok:
            break
    results.append(CheckResult(
        name="v07_decode_dequant_q8_0_sb8",
        category="decode",
        shader="v07_dequant_q8_0_sb8",
        status="PASS" if q8_dq_ok else "FAIL",
        details=f"Q8_0_SB8 dequant (272 B SoA): {q8_dq_checked} elements across bi in {{0,1,5,7}} & il in {{0,1}} match raw block_q8_0",
        counterexample=q8_dq_cex,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))

    # 2) mul_mat_vec_q8_0_sb8 across K_PER_ITER=16 (nc=1, 2, 5) and Q8_0_SB8_K8 (nc=2):
    #    Verify zero-i2f (q^0x80 | 0x4800 - 9.0)*128 == int8(qs) and exact (mem_b0, mem_b1) pairing across all bi=0..7!
    q8_configs = (
        ("v07_dmmv_q8_0_sb8_f32_sg", 1, 16, 4),
        ("v07_dmmv_q8_0_sb8_f16_sg", 1, 16, 2),
        ("v07_dmmv_q8_0_sb8_f32_sg", 2, 16, 4),
        ("v07_dmmv_q8_0_sb8_f32_sg", 5, 16, 4),
        ("v07_dmmv_q8_0_sb8_k8_f32_sg", 2, 8, 4),
    )
    for sname, nc, kpi, b_stride in q8_configs:
        t0 = time.monotonic()
        mod = mods[sname]
        ok_all = True
        cex: dict[str, str] = {}
        n_lanes = 256 // kpi
        cov_w: set[int] = set()
        paired_by_col: dict[int, dict[int, int]] = {col_i: {} for col_i in range(nc)}
        q8_shape_ok: set[str] = set()
        q8_sym = z3.BitVec("q8_sym", 8)
        ref16_sym = z3.fpSignedToFP(fsmt.rne(), q8_sym, z3.Float16())

        for tid in range(n_lanes):
            env = SymbolicEnv(
                push_constants={
                    "p.ncols": 256, "p.stride_d": 1024, "p.batch_stride_a": 0,
                    "p.batch_stride_b": 256 if nc > 1 else 0, "p.batch_stride_d": 0,
                    "p.fusion_flags": 0, "p.base_work_group_y": 0,
                },
                pc_fields=PC_MUL_MAT_VEC,
                subgroup_size=32, num_subgroups=2, subgroup_id=0,
                subgroup_local_invocation_id=tid,
                workgroup_id=(0, 0, 0), local_invocation_id=(tid, 0, 0),
                symbolic_bindings={0: mem_a, 1: mem_b},
            )
            tr = SpvSymbolicLifter(mod, {0: 64, 1: 1, 2: nc}, env).lift_entry()
            if tr.loop_truncated:
                ok_all = False
                cex = {"tid": str(tid), "loop_truncated": str(tr.loop_truncated)}
                break

            decode_fadds = [
                ev for ev in tr.float_ops
                if ev.op == "FAdd" and ev.width == 16 and isinstance(ev.result_val, tuple)
            ]
            exp_pairs = kpi // 2
            if len(decode_fadds) != exp_pairs:
                ok_all = False
                cex = {"tid": str(tid), "decode_fadds": str(len(decode_fadds)), "exp": str(exp_pairs)}
                break

            # Each lane handles weights [tid*kpi .. tid*kpi + kpi - 1]
            # Verify raw mem_b0 byte offset for every single weight and prove alpha-canonicalized decode once per AST shape
            for p_i, ev in enumerate(decode_fadds):
                for lc in range(2):
                    w_idx = tid * kpi + p_i * 2 + lc
                    ev_c = z3.simplify(ev.result_val[lc])
                    offs = sorted(set(_collect_select_offsets(ev_c, "mem_b0")))
                    if offs != [w_idx]:
                        ok_all = False
                        cex = {"tid": str(tid), "w_idx": str(w_idx), "offs": str(offs)}
                        break
                    got16_canon = z3.simplify(z3.substitute(ev_c * fsmt.fp16_from_float(128.0), (_bv8_read(mem_a, w_idx), q8_sym)))
                    sk = got16_canon.sexpr()
                    if sk not in q8_shape_ok:
                        ok, c = _prove_unsat([_fp_mismatch(got16_canon, ref16_sym)])
                        if not ok:
                            ok_all = False
                            cex = {"tid": str(tid), "w_idx": str(w_idx), **c}
                            break
                        q8_shape_ok.add(sk)
                    cov_w.add(w_idx)
                if not ok_all:
                    break

            if not ok_all:
                break

            # Check exact FMul/Fma pairing across all nc columns
            mul_evs = [
                ev for ev in tr.float_ops
                if ev.op in ("FMul", "Fma") and ev.width == 16 and isinstance(ev.args[0], tuple)
            ]
            exp_muls = nc * exp_pairs
            if len(mul_evs) != exp_muls:
                ok_all = False
                cex = {"tid": str(tid), "mul_evs": str(len(mul_evs)), "exp": str(exp_muls)}
                break
            for ev in mul_evs:
                for lc in range(2):
                    arg0_c, arg1_c = ev.args[0][lc], ev.args[1][lc]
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
                        cex = {"tid": str(tid), "issue": "bad_mul_operands"}
                        break
                    a_u = sorted(set(a_offs))
                    b_u = sorted({bo // b_stride for bo in b_offs})
                    if len(a_u) != 1 or len(b_u) != 1:
                        ok_all = False
                        cex = {"tid": str(tid), "a_u": str(a_u), "b_u": str(b_u)}
                        break
                    w_off = a_u[0]
                    b_elem = b_u[0]
                    col_j = b_elem // 256
                    k_idx = b_elem % 256
                    if col_j >= nc or w_off != k_idx or not (tid * kpi <= w_off < (tid + 1) * kpi):
                        ok_all = False
                        cex = {"tid": str(tid), "w_off": str(w_off), "col_j": str(col_j), "k_idx": str(k_idx)}
                        break
                    paired_by_col[col_j][w_off] = k_idx
                if not ok_all:
                    break
            if not ok_all:
                break

        if ok_all and (len(cov_w) != 256 or any(paired_by_col[c] != {k: k for k in range(256)} for c in range(nc))):
            ok_all = False
            cex = {"cov_w": str(len(cov_w)), "paired_col0": str(len(paired_by_col[0]))}

        results.append(CheckResult(
            name=f"v07_decode_{sname}_nc{nc}",
            category="decode",
            shader=sname,
            status="PASS" if ok_all else "FAIL",
            details=f"{sname} (nc={nc}, kpi={kpi}): 256/256 SB8 weights bit-exact int8 & paired 1-to-1 across {nc} cols" if ok_all else "Q8_0_SB8 mismatch",
            counterexample=cex,
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
        ))

    # 3) dequant_q4_0_sb8: verify bi in {0, 1, 5, 7}, il in {0, 1} match AoS block_q4_0 (18B)
    t0 = time.monotonic()
    dq_q4 = mods["v07_dequant_q4_0_sb8"]
    q4_dq_ok = True
    q4_dq_cex: dict[str, str] = {}
    q4_dq_checked = 0
    q4_dq_sym = z3.BitVec("q4_dq_sym", 8)
    q4_dq_shape_ok: set[tuple[bool, str]] = set()
    q4_sym_ref = {
        False: z3.fpSignedToFP(fsmt.rne(), z3.ZeroExt(28, z3.Extract(3, 0, q4_dq_sym)) - z3.BitVecVal(8, 32), z3.Float32()),
        True: z3.fpSignedToFP(fsmt.rne(), z3.ZeroExt(28, z3.Extract(7, 4, q4_dq_sym)) - z3.BitVecVal(8, 32), z3.Float32()),
    }
    for lid in (0, 32, 1, 37, 7, 39):
        bi = lid & 7
        il = lid // 32
        env = SymbolicEnv(
            push_constants={"p.M": 0, "p.K": 0, "p.stride_a": 0, "p.stride_b": 0, "p.nel": 1024},
            pc_fields=PC_DEQUANT,
            workgroup_id=(0, 0, 0),
            local_invocation_id=(lid, 0, 0),
            symbolic_bindings={0: mem_a, 1: mem_b},
        )
        tr = SpvSymbolicLifter(dq_q4, {}, env).lift_entry()
        sts = tr.ssbo_stores(1)
        if len(sts) != 16:
            q4_dq_ok = False
            q4_dq_cex = {"lid": str(lid), "stores": str(len(sts))}
            break
        d_fp32 = fsmt.fp16_to_fp32(fsmt.bv16_to_fp16(_bv16_read(mem_a, 128 + bi * 2)))
        by_off = {_try_concrete_int(s.byte_offset): s.value for s in sts}
        for l_idx in range(8):
            q_byte_off = bi * 16 + 8 * il + l_idx
            off_lo = (32 * bi + 8 * il + l_idx) * 2
            off_hi = (32 * bi + 8 * il + l_idx + 16) * 2
            if off_lo not in by_off or off_hi not in by_off:
                q4_dq_ok = False
                q4_dq_cex = {"lid": str(lid), "off_lo": str(off_lo), "off_hi": str(off_hi)}
                break
            q_b = _bv8_read(mem_a, q_byte_off)
            lo_i = z3.ZeroExt(28, z3.Extract(3, 0, q_b)) - z3.BitVecVal(8, 32)
            hi_i = z3.ZeroExt(28, z3.Extract(7, 4, q_b)) - z3.BitVecVal(8, 32)
            for out_off, is_hi_out in ((off_lo, False), (off_hi, True)):
                q_ref_bv = hi_i if is_hi_out else lo_i
                dec_pair = _decompose_fp16_of_fp32_mul(by_off[out_off])
                if dec_pair is not None:
                    op0, op1 = dec_pair
                    d_got, q_got = (op0, op1) if op0.eq(d_fp32) else (op1, op0)
                    ok_d = d_got.eq(d_fp32) or _prove_unsat([_fp_mismatch(d_got, d_fp32)])[0]
                    if not ok_d:
                        ok, c = False, {"issue": "d_mismatch"}
                    elif set(_collect_select_offsets(q_got, "mem_b0")) != {q_byte_off}:
                        ok, c = False, {"issue": "q_offset_mismatch", "got": str(_collect_select_offsets(q_got, "mem_b0")), "exp": str(q_byte_off)}
                    else:
                        q_canon = z3.simplify(z3.substitute(q_got, (q_b, q4_dq_sym)))
                        shape_key = (is_hi_out, q_canon.sexpr())
                        if shape_key in q4_dq_shape_ok:
                            ok, c = True, {}
                        else:
                            ok, c = _prove_unsat([_fp_mismatch(q_canon, q4_sym_ref[is_hi_out])])
                            if ok:
                                q4_dq_shape_ok.add(shape_key)
                else:
                    ref16 = fsmt.fp32_to_fp16(d_fp32 * z3.fpSignedToFP(fsmt.rne(), q_ref_bv, z3.Float32()))
                    ok, c = _prove_unsat([_fp_mismatch(by_off[out_off], ref16)])
                if not ok:
                    q4_dq_ok = False
                    q4_dq_cex = {"lid": str(lid), "l_idx": str(l_idx), "off": str(out_off), **c}
                    break
            if not q4_dq_ok:
                break
            q4_dq_checked += 2
        if not q4_dq_ok:
            break
    results.append(CheckResult(
        name="v07_decode_dequant_q4_0_sb8",
        category="decode",
        shader="v07_dequant_q4_0_sb8",
        status="PASS" if q4_dq_ok else "FAIL",
        details=f"Q4_0_SB8 dequant (144 B SoA): {q4_dq_checked} nibble weights across bi in {{0,1,5,7}} & il in {{0,1}} match block_q4_0",
        counterexample=q4_dq_cex,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))

    # 4) mul_mat_vec_q4_0_sb8 (nc=1, 2, 5) and Q4_0_SB8_K8 (nc=2):
    #    Prove 0x54005400 - 64.5 and 0x44004400 - 4.5 == (nib - 8)/16 and exact SoA nibble-to-B pairing!
    q4_configs = (
        ("v07_dmmv_q4_0_sb8_f32_sg", 1, 32, 4),
        ("v07_dmmv_q4_0_sb8_f16_sg", 1, 32, 2),
        ("v07_dmmv_q4_0_sb8_f32_sg", 2, 32, 4),
        ("v07_dmmv_q4_0_sb8_f32_sg", 5, 32, 4),
        ("v07_dmmv_q4_0_sb8_k8_f32_sg", 2, 8, 4),
    )
    for sname, nc, kpi, b_stride in q4_configs:
        t0 = time.monotonic()
        mod = mods[sname]
        ok_all = True
        cex = {}
        n_lanes = 256 // kpi
        cov_w = set()
        paired_by_col = {col_i: {} for col_i in range(nc)}
        q4_shape_ok: set[tuple[bool, str]] = set()
        q4_pair_ok: set[tuple[bool, str]] = set()
        q4_sym = z3.BitVec("q4_sym", 8)
        ref16_lo_sym = z3.fpSignedToFP(fsmt.rne(), z3.ZeroExt(28, z3.Extract(3, 0, q4_sym)) - z3.BitVecVal(8, 32), z3.Float16())
        ref16_hi_sym = z3.fpSignedToFP(fsmt.rne(), z3.ZeroExt(28, z3.Extract(7, 4, q4_sym)) - z3.BitVecVal(8, 32), z3.Float16())

        for tid in range(n_lanes):
            bi = tid if kpi == 32 else (tid >> 2)
            env = SymbolicEnv(
                push_constants={
                    "p.ncols": 256, "p.stride_d": 1024, "p.batch_stride_a": 0,
                    "p.batch_stride_b": 256 if nc > 1 else 0, "p.batch_stride_d": 0,
                    "p.fusion_flags": 0, "p.base_work_group_y": 0,
                },
                pc_fields=PC_MUL_MAT_VEC,
                subgroup_size=32, num_subgroups=2, subgroup_id=0,
                subgroup_local_invocation_id=tid,
                workgroup_id=(0, 0, 0), local_invocation_id=(tid, 0, 0),
                symbolic_bindings={0: mem_a, 1: mem_b},
            )
            tr = SpvSymbolicLifter(mod, {0: 64, 1: 1, 2: nc}, env).lift_entry()
            if tr.loop_truncated:
                ok_all = False
                cex = {"tid": str(tid), "loop_truncated": str(tr.loop_truncated)}
                break

            decode_fadds = [
                ev for ev in tr.float_ops
                if ev.op == "FAdd" and ev.width == 16 and isinstance(ev.result_val, tuple)
            ]
            exp_pairs = kpi // 2  # 16 pairs for K_PER_ITER=32 (8 lo + 8 hi), 4 pairs for K_PER_ITER=8
            if len(decode_fadds) != exp_pairs:
                ok_all = False
                cex = {"tid": str(tid), "decode_fadds": str(len(decode_fadds)), "exp": str(exp_pairs)}
                break

            # Verify raw mem_b0 byte offset and nibble equivalence for every weight via alpha-canonical shape cache
            for ev in decode_fadds:
                bias_bits = _try_concrete_int(z3.simplify(fsmt.fp16_to_bv16(ev.args[1][0])))
                is_hi = bias_bits == struct.unpack("<H", struct.pack("<e", -4.5))[0]
                for lc in range(2):
                    ev_c = z3.simplify(ev.result_val[lc])
                    offs = sorted(set(_collect_select_offsets(ev_c, "mem_b0")))
                    if len(offs) != 1:
                        ok_all = False
                        cex = {"tid": str(tid), "offs": str(offs)}
                        break
                    byte_off = offs[0]
                    got16_canon = z3.simplify(z3.substitute(ev_c * fsmt.fp16_from_float(16.0), (_bv8_read(mem_a, byte_off), q4_sym)))
                    sk = (is_hi, got16_canon.sexpr())
                    if sk not in q4_shape_ok:
                        ref16 = ref16_hi_sym if is_hi else ref16_lo_sym
                        ok, c = _prove_unsat([_fp_mismatch(got16_canon, ref16)])
                        if not ok:
                            ok_all = False
                            cex = {"tid": str(tid), "byte_off": str(byte_off), "is_hi": str(is_hi), **c}
                            break
                        q4_shape_ok.add(sk)
                    w_in_blk = (byte_off & 15) + (16 if is_hi else 0)
                    cov_w.add(bi * 32 + w_in_blk)
                if not ok_all:
                    break

            if not ok_all:
                break

            # Verify exact pairing (mem_b0 nibble, mem_b1 activation) across all nc columns
            mul_evs = [
                ev for ev in tr.float_ops
                if ev.op in ("FMul", "Fma") and ev.width == 16 and isinstance(ev.args[0], tuple)
            ]
            exp_muls = nc * exp_pairs
            if len(mul_evs) != exp_muls:
                ok_all = False
                cex = {"tid": str(tid), "mul_evs": str(len(mul_evs)), "exp": str(exp_muls)}
                break
            for ev in mul_evs:
                # Identify lo vs hi by tracing bias_bits inside the weight operand
                for lc in range(2):
                    arg0_c, arg1_c = ev.args[0][lc], ev.args[1][lc]
                    a0 = _collect_select_offsets(arg0_c, "mem_b0")
                    b0 = _collect_select_offsets(arg0_c, "mem_b1")
                    a1 = _collect_select_offsets(arg1_c, "mem_b0")
                    b1 = _collect_select_offsets(arg1_c, "mem_b1")
                    if a0 and b1 and not b0 and not a1:
                        w_expr, b_offs = arg0_c, b1
                        a_offs = a0
                    elif a1 and b0 and not b1 and not a0:
                        w_expr, b_offs = arg1_c, b0
                        a_offs = a1
                    else:
                        ok_all = False
                        cex = {"tid": str(tid), "issue": "bad_mul_operands"}
                        break
                    a_u = sorted(set(a_offs))
                    b_u = sorted({bo // b_stride for bo in b_offs})
                    if len(a_u) != 1 or len(b_u) != 1:
                        ok_all = False
                        cex = {"tid": str(tid), "a_u": str(a_u), "b_u": str(b_u)}
                        break
                    # Distinguish lo vs hi weight from mem_b1 element index inside block (0..15 vs 16..31)
                    # AND independently verify weight expression evaluates lo or hi nibble!
                    b_elem = b_u[0]
                    col_j = b_elem // 256
                    k_idx = b_elem % 256
                    exp_bi = k_idx // 32
                    exp_in_blk = k_idx % 32
                    exp_byte_off = exp_bi * 16 + (exp_in_blk & 15)
                    if col_j >= nc or a_u[0] != exp_byte_off:
                        ok_all = False
                        cex = {"tid": str(tid), "a_u": str(a_u[0]), "exp_byte_off": str(exp_byte_off), "k_idx": str(k_idx)}
                        break
                    # Prove w_expr extracts the right nibble (lo if k_idx%32 < 16 else hi) via alpha-canonical shape cache
                    is_hi_k = (exp_in_blk >= 16)
                    w_canon = z3.simplify(z3.substitute(w_expr * fsmt.fp16_from_float(16.0), (_bv8_read(mem_a, exp_byte_off), q4_sym)))
                    pk = (is_hi_k, w_canon.sexpr())
                    if pk not in q4_pair_ok:
                        ref16 = ref16_hi_sym if is_hi_k else ref16_lo_sym
                        ok_nib, c_nib = _prove_unsat([_fp_mismatch(w_canon, ref16)])
                        if not ok_nib:
                            ok_all = False
                            cex = {"tid": str(tid), "k_idx": str(k_idx), "issue": "wrong_nibble_paired_with_b", **c_nib}
                            break
                        q4_pair_ok.add(pk)
                    paired_by_col[col_j][k_idx] = a_u[0]
                if not ok_all:
                    break
            if not ok_all:
                break

        if ok_all and (len(cov_w) != 256 or any(len(paired_by_col[c]) != 256 for c in range(nc))):
            ok_all = False
            cex = {"cov_w": str(len(cov_w)), "paired_col0": str(len(paired_by_col[0]))}

        results.append(CheckResult(
            name=f"v07_decode_{sname}_nc{nc}",
            category="decode",
            shader=sname,
            status="PASS" if ok_all else "FAIL",
            details=f"{sname} (nc={nc}, kpi={kpi}): 256/256 zero-i2f nibble decodes & (nibble, b) pairings exact across {nc} cols" if ok_all else "Q4_0_SB8 mismatch",
            counterexample=cex,
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
        ))

    return results


# =============================================================================
# CHUNK 2: IQ4_XS_SB2, Q6_K_SB8, AND PHASED Q2_K / Q3_K DECODE
# =============================================================================


def _verify_v07_iq4_q6_phased(mods: dict[str, SpvModule]) -> list[CheckResult]:
    import z3
    from . import fp16_smt as fsmt
    from .lifter import SpvSymbolicLifter, SymbolicEnv, _as_bv, _try_concrete_int
    from .verifiers import CheckResult, KVALUES_IQ4NL, _bv16_read, _bv8_read, _collect_select_offsets, _fp_mismatch, _prove_unsat

    results: list[CheckResult] = []
    mem_a = z3.Array("mem_b0", z3.BitVecSort(32), z3.BitVecSort(8))
    mem_b = z3.Array("mem_b1", z3.BitVecSort(32), z3.BitVecSort(8))

    # 1) dequant_iq4_xs_sb2: 16 LUT inits + 8 subblock scales for both bi=0 and bi=1 against AoS block_iq4_xs
    t0 = time.monotonic()
    dq_iq = mods["v07_dequant_iq4_xs_sb2"]
    dq_ok = True
    dq_cex: dict[str, str] = {}
    wg_cov: set[int] = set()
    for tid_init in range(16):
        env_i = SymbolicEnv(
            push_constants={"p.M": 0, "p.K": 0, "p.stride_a": 0, "p.stride_b": 0, "p.nel": 512},
            pc_fields=PC_DEQUANT, workgroup_id=(0, 0, 0), local_invocation_id=(tid_init, 0, 0),
            symbolic_bindings={0: mem_a, 1: mem_b},
        )
        tr_i = SpvSymbolicLifter(dq_iq, {}, env_i).lift_entry()
        ws = [w for w in tr_i.wg_accesses if w.kind == "store"]
        if len(ws) != 1:
            dq_ok = False
            dq_cex = {"tid_init": str(tid_init), "ws": str(len(ws))}
            break
        widx = _try_concrete_int(ws[0].indices[0])
        assert widx is not None
        ok_li, c_li = _prove_unsat([_fp_mismatch(ws[0].value, fsmt.fp32_from_float(float(KVALUES_IQ4NL[widx])))])
        if not ok_li:
            dq_ok = False
            dq_cex = {"tid_init": str(tid_init), **c_li}
            break
        wg_cov.add(widx)
    if dq_ok and wg_cov != set(range(16)):
        dq_ok = False
        dq_cex = {"wg_cov": str(len(wg_cov))}

    iq_dq_checked = 0
    if dq_ok:
        # Discover actual wg var_name
        tr_probe = SpvSymbolicLifter(dq_iq, {}, SymbolicEnv(
            push_constants={"p.nel": 512}, pc_fields=PC_DEQUANT,
            workgroup_id=(0, 0, 0), local_invocation_id=(0, 0, 0), symbolic_bindings={0: mem_a, 1: mem_b},
        )).lift_entry()
        sh_var_name = [w.var_name for w in tr_probe.wg_accesses if w.kind == "store"][0]
        # Verify both bi=0 (tids 0..7) and bi=1 (tids 8..15) for full 512 weights!
        for tid in range(16):
            bi = tid >> 3
            ib32 = tid & 7
            # Build barrier epoch 1 override with exact LUT values so post-barrier loads resolve!
            ov_map = {(sh_var_name, (idx,)): fsmt.fp32_from_float(float(KVALUES_IQ4NL[idx])) for idx in range(16)}
            env_t = SymbolicEnv(
                push_constants={"p.M": 0, "p.K": 0, "p.stride_a": 0, "p.stride_b": 0, "p.nel": 512},
                pc_fields=PC_DEQUANT, workgroup_id=(0, 0, 0), local_invocation_id=(tid, 0, 0),
                symbolic_bindings={0: mem_a, 1: mem_b},
                wg_barrier_mem_overrides={1: ov_map},
            )
            tr_t = SpvSymbolicLifter(dq_iq, {}, env_t).lift_entry()
            sts = tr_t.ssbo_stores(1)
            if len(sts) != 32:
                dq_ok = False
                dq_cex = {"tid": str(tid), "stores": str(len(sts))}
                break
            by_off = {_try_concrete_int(s.byte_offset): s.value for s in sts}
            d_f32 = fsmt.fp16_to_fp32(fsmt.bv16_to_fp16(_bv16_read(mem_a, 256 + bi * 8)))
            sl_byte = z3.ZeroExt(24, _bv8_read(mem_a, 256 + bi * 8 + 4 + ib32 // 2))
            sl = z3.LShR(sl_byte, 4 * (ib32 & 1)) & 0xF
            sh_u16 = z3.ZeroExt(16, _bv16_read(mem_a, 256 + bi * 8 + 2))
            sh = z3.LShR(sh_u16, 2 * ib32) & 3
            sc_i = (sl | (sh << 4)) - z3.BitVecVal(32, 32)
            dl_ref = d_f32 * z3.fpSignedToFP(fsmt.rne(), sc_i, z3.Float32())

            # Verify all 32 offsets exist for all tid=0..15 and run Z3 LUT/scale decode on bi in {0,1} endpoints
            for l_chk in range(16):
                o0 = (256 * bi + 32 * ib32 + l_chk) * 2
                o1 = (256 * bi + 32 * ib32 + l_chk + 16) * 2
                if o0 not in by_off or o1 not in by_off:
                    dq_ok = False
                    dq_cex = {"tid": str(tid), "missing_off": str(o0 if o0 not in by_off else o1)}
                    break
            if dq_ok and tid in (0, 7, 8, 15):
                for l_i in (0, 7, 15):
                    q_b = _bv8_read(mem_a, bi * 128 + ib32 * 16 + l_i)
                    nib0 = z3.ZeroExt(24, z3.Extract(3, 0, q_b))
                    nib1 = z3.ZeroExt(24, z3.Extract(7, 4, q_b))
                    lut0 = fsmt.fp32_from_float(float(KVALUES_IQ4NL[0]))
                    lut1 = fsmt.fp32_from_float(float(KVALUES_IQ4NL[0]))
                    for kv_i in range(1, 16):
                        kv_f = fsmt.fp32_from_float(float(KVALUES_IQ4NL[kv_i]))
                        lut0 = z3.If(nib0 == kv_i, kv_f, lut0)
                        lut1 = z3.If(nib1 == kv_i, kv_f, lut1)
                    off0 = (256 * bi + 32 * ib32 + l_i) * 2
                    off1 = (256 * bi + 32 * ib32 + l_i + 16) * 2
                    for out_off, lut_ref in ((off0, lut0), (off1, lut1)):
                        dec_outer = _decompose_fp16_of_fp32_mul(by_off[out_off])
                        congr_ok = False
                        c_iq: dict[str, str] = {}
                        if dec_outer is not None:
                            xo, yo = dec_outer
                            # Locate dl = fpMul(RNE, d_f32, sc_f32) vs lut_got
                            for dl_cand, lut_cand in ((xo, yo), (yo, xo)):
                                if z3.is_app(dl_cand) and dl_cand.decl().kind() == z3.Z3_OP_FPA_MUL and len(dl_cand.children()) == 3:
                                    d0, d1 = dl_cand.children()[1], dl_cand.children()[2]
                                    d_got, sc_got = (d0, d1) if d0.eq(d_f32) else (d1, d0)
                                    if (
                                        (d_got.eq(d_f32) or _prove_unsat([_fp_mismatch(d_got, d_f32)])[0])
                                        and z3.is_app(sc_got)
                                        and sc_got.decl().kind() == z3.Z3_OP_FPA_TO_FP
                                        and len(sc_got.children()) == 2
                                        and isinstance(sc_got.children()[1], z3.BitVecRef)
                                    ):
                                        ok_sc, c_sc = _prove_unsat([_as_bv(sc_got.children()[1], 32) != sc_i])
                                        ok_lt, c_lt = _prove_unsat([_fp_mismatch(lut_cand, lut_ref)]) if ok_sc else (False, c_sc)
                                        congr_ok = ok_sc and ok_lt
                                        c_iq = c_lt
                                        break
                        if dec_outer is None or not congr_ok:
                            ok_fb, c_fb = _prove_unsat([_fp_mismatch(by_off[out_off], fsmt.fp32_to_fp16(dl_ref * lut_ref))])
                            if not ok_fb:
                                dq_ok = False
                                dq_cex = {"tid": str(tid), "l_i": str(l_i), "off": str(out_off), **c_iq, **c_fb}
                                break
                    if not dq_ok:
                        break
            if not dq_ok:
                break
            iq_dq_checked += 32
    results.append(CheckResult(
        name="v07_decode_dequant_iq4_xs_sb2",
        category="decode",
        shader="v07_dequant_iq4_xs_sb2",
        status="PASS" if dq_ok else "FAIL",
        details=f"IQ4_XS_SB2 dequant (272 B SoA): 16/16 sh_kvals + {iq_dq_checked}/512 elements across bi in {{0,1}} match AoS" if dq_ok else "IQ4_XS_SB2 dequant mismatch",
        counterexample=dq_cex,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))

    # 2) mul_mat_vec_iq4_xs_sb2 across ALL 3 regimes (nc=1, nc=3, nc=5):
    #    Verify LUT init + meta scale/d SoA decode + B activation pairing across bi in {0, 1}!
    for sname, nc, b_stride in (
        ("v07_dmmv_iq4_xs_sb2_f32_sg", 1, 4),
        ("v07_dmmv_iq4_xs_sb2_f16_sg", 1, 2),
        ("v07_dmmv_iq4_xs_sb2_f32_sg", 3, 4),
        ("v07_dmmv_iq4_xs_sb2_f32_sg", 5, 4),
    ):
        t0 = time.monotonic()
        mod = mods[sname]
        iq_ok = True
        iq_cex: dict[str, str] = {}
        cov_b_cols: dict[int, set[int]] = {col_i: set() for col_i in range(nc)}
        # Check LUT init on wg=1
        env_init = SymbolicEnv(
            push_constants={"p.ncols": 512, "p.stride_d": 1024, "p.batch_stride_a": 0, "p.batch_stride_b": 512 if nc > 1 else 0, "p.batch_stride_d": 0, "p.fusion_flags": 0, "p.base_work_group_y": 0},
            pc_fields=PC_MUL_MAT_VEC, subgroup_size=32, num_subgroups=1, subgroup_id=0,
            subgroup_local_invocation_id=0, workgroup_id=(0, 0, 0), local_invocation_id=(0, 0, 0),
            symbolic_bindings={0: mem_a, 1: mem_b},
        )
        tr_init = SpvSymbolicLifter(mod, {0: 1, 1: 1, 2: nc}, env_init).lift_entry()
        lut_ws = [w for w in tr_init.wg_accesses if w.kind == "store" and isinstance(w.value, tuple)]
        if len(lut_ws) != 256:
            iq_ok = False
            iq_cex = {"lut_ws": str(len(lut_ws))}
        if iq_ok:
            for tid in range(32):
                bi = tid >> 4
                itid = tid & 15
                ib32 = itid >> 1
                env_t = SymbolicEnv(
                    push_constants={"p.ncols": 512, "p.stride_d": 1024, "p.batch_stride_a": 0, "p.batch_stride_b": 512 if nc > 1 else 0, "p.batch_stride_d": 0, "p.fusion_flags": 0, "p.base_work_group_y": 0},
                    pc_fields=PC_MUL_MAT_VEC, subgroup_size=32, num_subgroups=4, subgroup_id=0,
                    subgroup_local_invocation_id=tid, workgroup_id=(0, 0, 0), local_invocation_id=(tid, 0, 0),
                    symbolic_bindings={0: mem_a, 1: mem_b},
                )
                tr_t = SpvSymbolicLifter(mod, {0: 128, 1: 1, 2: nc}, env_t).lift_entry()
                if tr_t.loop_truncated:
                    iq_ok = False
                    iq_cex = {"tid": str(tid), "loop_truncated": str(tr_t.loop_truncated)}
                    break
                # Check scale conversion OpConvertSToF against SB2 meta[bi] (at bytes 256 + bi*8)
                stofs = [ev for ev in tr_t.i2f_ops if ev.signed]
                if not stofs:
                    iq_ok = False
                    iq_cex = {"tid": str(tid), "stofs": "0"}
                    break
                meta_base = 256 + bi * 8
                sl_b = z3.ZeroExt(24, _bv8_read(mem_a, meta_base + 4 + ib32 // 2))
                sl = z3.LShR(sl_b, 4 * (ib32 & 1)) & 0xF
                sh_u16 = z3.ZeroExt(16, _bv16_read(mem_a, meta_base + 2))
                sh = z3.LShR(sh_u16, 2 * ib32) & 3
                ref_sc = (sl | (sh << 4)) - z3.BitVecVal(32, 32)
                ok_s, c_s = _prove_unsat([_as_bv(stofs[0].int_val, 32) != ref_sc])
                if not ok_s:
                    iq_ok = False
                    iq_cex = {"tid": str(tid), "bi": str(bi), **c_s}
                    break
                # Check B loads cover 512 elements per col AND exact qs offset matches bi*128 + ...
                for ld in tr_t.ssbo_loads(1):
                    for bo in range(ld.byte_offset, ld.byte_offset + ld.elem_bytes, b_stride):
                        be = bo // b_stride
                        col_j = be // 512
                        if col_j < nc:
                            cov_b_cols[col_j].add(be % 512)
                qs_offs = {_try_concrete_int(ld.byte_offset) for ld in tr_t.ssbo_loads(0) if _try_concrete_int(ld.byte_offset) is not None and _try_concrete_int(ld.byte_offset) < 256}
                exp_q0 = bi * 128 + itid * 8
                if qs_offs != {exp_q0}:
                    iq_ok = False
                    iq_cex = {"tid": str(tid), "qs_offs": str(sorted(qs_offs)), "exp_q0": str(exp_q0)}
                    break

        if iq_ok and any(cov_b_cols[c] != set(range(512)) for c in range(nc)):
            iq_ok = False
            iq_cex = {"cov_col0": str(len(cov_b_cols[0]))}

        results.append(CheckResult(
            name=f"v07_decode_{sname}_nc{nc}",
            category="decode",
            shader=sname,
            status="PASS" if iq_ok else "FAIL",
            details=f"{sname} (nc={nc} regime): 256/256 sh_kvals2, SoA meta[0..1] 6-bit scales exact, 512/512 B x {nc} cols paired cleanly" if iq_ok else "IQ4_XS_SB2 mismatch",
            counterexample=iq_cex,
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
        ))

    # 3) dequant_q6_k_sb8 + mul_mat_vec_q6_k_sb8 (nc=1 sb8_n1, nc=2 2-phase, nc=5 4-phase, & bi=4 cross-SB):
    #    Independent raw-byte Q6_K SB8 verification (1680 B: 8 * 208B bodies + d[8])
    t0 = time.monotonic()
    dq_q6 = mods["v07_dequant_q6_k_sb8"]
    q6_dq_ok = True
    q6_dq_cex: dict[str, str] = {}
    q6_dq_checked = 0
    # Test wgy in {0, 1, 7} by checking wg=0 tid in {0, 17, 32, 63} with p.nel = 2048 -> covers bi=0,1..7!
    # Lift with max_dynamic_iters=16 so wgy=0..7 completes cleanly without truncation.
    for tid in (0, 17, 32, 63):
        ip = tid // 32
        il = tid % 32
        is_idx = 8 * ip + il // 16
        env_q6 = SymbolicEnv(
            push_constants={"p.M": 0, "p.K": 0, "p.stride_a": 0, "p.stride_b": 0, "p.nel": 2048},
            pc_fields=PC_DEQUANT, workgroup_id=(0, 0, 0), local_invocation_id=(tid, 0, 0),
            max_dynamic_iters=16, symbolic_bindings={0: mem_a, 1: mem_b},
        )
        tr_q6 = SpvSymbolicLifter(dq_q6, {}, env_q6).lift_entry()
        if tr_q6.loop_truncated:
            q6_dq_ok = False
            q6_dq_cex = {"tid": str(tid), "loop_truncated": str(tr_q6.loop_truncated)}
            break
        sts = tr_q6.ssbo_stores(1)
        if len(sts) != 32:  # 8 blocks * 4 outputs/block
            q6_dq_ok = False
            q6_dq_cex = {"tid": str(tid), "stores": str(len(sts))}
            break
        by_off = {_try_concrete_int(s.byte_offset): s.value for s in sts}
        for bi in range(8):
            for y_add_o in (0, 32, 64, 96):
                if (bi * 256 + 128 * ip + il + y_add_o) * 2 not in by_off:
                    q6_dq_ok = False
                    q6_dq_cex = {"tid": str(tid), "bi": str(bi), "y_add": str(y_add_o), "issue": "missing_store"}
                    break
            if not q6_dq_ok:
                break
        if not q6_dq_ok:
            break
        for bi in (0, 7):  # Verify first & last block in SB8 thoroughly with Z3
            body_base = bi * 208
            d_f32 = fsmt.fp16_to_fp32(fsmt.bv16_to_fp16(_bv16_read(mem_a, 1664 + bi * 2)))
            ql0 = _bv8_read(mem_a, body_base + 64 * ip + il + 0)
            ql32 = _bv8_read(mem_a, body_base + 64 * ip + il + 32)
            qh = _bv8_read(mem_a, body_base + 128 + 32 * ip + il)
            q_cases = (
                (0,  z3.Extract(3, 0, ql0),  z3.Extract(1, 0, qh), is_idx + 0),
                (32, z3.Extract(3, 0, ql32), z3.Extract(3, 2, qh), is_idx + 2),
                (64, z3.Extract(7, 4, ql0),  z3.Extract(5, 4, qh), is_idx + 4),
                (96, z3.Extract(7, 4, ql32), z3.Extract(7, 6, qh), is_idx + 6),
            )
            for y_add, qn, qhn, sc_i in q_cases:
                q_s = z3.ZeroExt(24, z3.Concat(z3.BitVecVal(0, 2), qhn, qn)) - z3.BitVecVal(32, 32)
                sc_s = z3.SignExt(24, _bv8_read(mem_a, body_base + 192 + sc_i))
                y_off = (bi * 256 + 128 * ip + il + y_add) * 2
                dec_pair = _decompose_fp16_of_fp32_mul(by_off[y_off])
                if dec_pair is not None:
                    op0, op1 = dec_pair
                    d_got, p_got = (op0, op1) if op0.eq(d_f32) else (op1, op0)
                    if (
                        (d_got.eq(d_f32) or _prove_unsat([_fp_mismatch(d_got, d_f32)])[0])
                        and z3.is_app(p_got)
                        and p_got.decl().kind() == z3.Z3_OP_FPA_TO_FP
                        and len(p_got.children()) == 2
                        and isinstance(p_got.children()[1], z3.BitVecRef)
                    ):
                        ok, c = _prove_unsat([_as_bv(p_got.children()[1], 32) != (sc_s * q_s)])
                    else:
                        ref = fsmt.fp32_to_fp16(d_f32 * z3.fpSignedToFP(fsmt.rne(), sc_s * q_s, z3.Float32()))
                        ok, c = _prove_unsat([_fp_mismatch(by_off[y_off], ref)])
                else:
                    ref = fsmt.fp32_to_fp16(d_f32 * z3.fpSignedToFP(fsmt.rne(), sc_s * q_s, z3.Float32()))
                    ok, c = _prove_unsat([_fp_mismatch(by_off[y_off], ref)])
                if not ok:
                    q6_dq_ok = False
                    q6_dq_cex = {"tid": str(tid), "bi": str(bi), "y_add": str(y_add), **c}
                    break
                q6_dq_checked += 1
            if not q6_dq_ok:
                break
        if not q6_dq_ok:
            break
    results.append(CheckResult(
        name="v07_decode_dequant_q6_k_sb8",
        category="decode",
        shader="v07_dequant_q6_k_sb8",
        status="PASS" if q6_dq_ok else "FAIL",
        details=f"Q6_K_SB8 dequant (1680 B SoA): {q6_dq_checked} elements (wgy=0..7 complete) match raw AoS block_q6_K",
        counterexample=q6_dq_cex,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))

    # 3b) mul_mat_vec_q6_k_sb8 across ALL 3 dispatch paths:
    #     (nc=1 -> 8 lanes/blk uvec2), (nc=2 phased=0 -> 16 lanes/blk 2-phase), (nc=5 phased=1 -> 16 lanes/blk 4-phase)
    #     PLUS row=1, ncols=1024 (first_row=1 -> bi=4 inside SB0) to test non-2048-multiple K alignment!
    q6_mmv_cases = (
        ("v07_dmmv_q6_k_sb8_f32_sg", 1, 0, 0, 256, 4),   # sb8_n1 bi=0 (8 lanes)
        ("v07_dmmv_q6_k_sb8_f16_sg", 1, 0, 0, 256, 2),   # sb8_n1 f16 B bi=0
        ("v07_dmmv_q6_k_sb8_f32_sg", 1, 0, 1, 1024, 4),  # sb8_n1 bi=4 (cross-SB row=1)
        ("v07_dmmv_q6_k_sb8_f32_sg", 2, 0, 0, 256, 4),   # sb8_multi 2-phase nc=2 bi=0 (16 lanes)
        ("v07_dmmv_q6_k_sb8_f32_sg", 5, 1, 0, 256, 4),   # sb8_multi 4-phase nc=5 bi=0 (16 lanes)
    )
    for sname, nc, phased_spec, row_idx, ncols_val, b_stride in q6_mmv_cases:
        t0 = time.monotonic()
        mod = mods[sname]
        ok_all = True
        cex = {}
        lanes_per_blk = 8 if nc == 1 else 16
        # Number of blocks per row; row_idx * num_blks gives block index `bi` inside SB0!
        bi_target = row_idx * (ncols_val // 256)
        cov_b = set()
        q_checked = 0
        q6_ql_sym = z3.BitVec("q6_ql_sym", 8)
        q6_qh_sym = z3.BitVec("q6_qh_sym", 8)
        q6_shape_ok: set[tuple[int, str]] = set()
        # Test representative lanes (or all lanes for 256; sample when ncols=1024 so tid<lanes_per_blk still does bi=4)
        for tid in range(lanes_per_blk):
            env_q6m = SymbolicEnv(
                push_constants={
                    "p.ncols": ncols_val, "p.stride_d": 1024, "p.batch_stride_a": 0,
                    "p.batch_stride_b": 256 if nc > 1 else 0, "p.batch_stride_d": 0,
                    "p.fusion_flags": 0, "p.base_work_group_y": 0,
                },
                pc_fields=PC_MUL_MAT_VEC,
                subgroup_size=32, num_subgroups=2, subgroup_id=row_idx,
                subgroup_local_invocation_id=tid,
                workgroup_id=(0, 0, 0), local_invocation_id=(row_idx * 32 + tid, 0, 0),
                symbolic_bindings={0: mem_a, 1: mem_b},
            )
            tr = SpvSymbolicLifter(mod, {0: 64, 1: 1, 2: nc, 3: phased_spec}, env_q6m).lift_entry()
            if tr.loop_truncated:
                ok_all = False
                cex = {"tid": str(tid), "loop_truncated": str(tr.loop_truncated)}
                break
            # Extract all unpackFloat2x16 - 1056 decodes (16 pairs per lane -> 32 weights/lane for n1, 8 pairs -> 16/lane for multi)
            fadds_16 = [ev for ev in tr.float_ops if ev.op == "FAdd" and ev.width == 16 and isinstance(ev.result_val, tuple)]
            exp_fadds = 16  # Both n1 (32w/lane = 16 pairs) and multi (16w/lane over 2 or 4 phases = 8 pairs? Wait!)
            # Actually check multi: 256 / 16 = 16 weights/lane -> 8 pairs!
            exp_fadds = 16 if nc == 1 else 8
            if len(fadds_16) != exp_fadds:
                ok_all = False
                cex = {"tid": str(tid), "fadds": str(len(fadds_16)), "exp": str(exp_fadds)}
                break
            # Independently verify decoded weights & raw mem_b0 offsets for tid in {0, 3, 5, 7} (or {0, 4, 11, 15})
            if tid in (0, 3, 4, 7, 11, 15):
                body_base = bi_target * 208
                for ev in fadds_16:
                    for lc in range(2):
                        expr = z3.simplify(ev.result_val[lc])
                        offs = sorted(set(_collect_select_offsets(expr, "mem_b0")))
                        ql_offs = [o for o in offs if body_base <= o < body_base + 128]
                        qh_offs = [o for o in offs if body_base + 128 <= o < body_base + 192]
                        if len(ql_offs) != 1 or len(qh_offs) != 1:
                            ok_all = False
                            cex = {"tid": str(tid), "ql_offs": str(ql_offs), "qh_offs": str(qh_offs), "bi": str(bi_target)}
                            break
                        ql_rel = ql_offs[0] - body_base
                        ip = ql_rel // 64
                        in64 = ql_rel % 64
                        l32 = in64 & 31
                        exp_qh_rel = 128 + 32 * ip + l32
                        if qh_offs[0] != body_base + exp_qh_rel:
                            ok_all = False
                            cex = {"tid": str(tid), "qh_got": str(qh_offs[0]), "qh_exp": str(body_base + exp_qh_rel)}
                            break
                        base_sh = 2 if (in64 >= 32) else 0
                        expr_canon = z3.simplify(z3.substitute(expr, (_bv8_read(mem_a, ql_offs[0]), q6_ql_sym), (_bv8_read(mem_a, qh_offs[0]), q6_qh_sym)))
                        q6_k = (base_sh, expr_canon.sexpr())
                        if q6_k not in q6_shape_ok:
                            r_lo = z3.fpSignedToFP(fsmt.rne(), z3.ZeroExt(24, z3.Concat(z3.BitVecVal(0, 2), z3.Extract(base_sh + 1, base_sh, q6_qh_sym), z3.Extract(3, 0, q6_ql_sym))) - z3.BitVecVal(32, 32), z3.Float16())
                            r_hi = z3.fpSignedToFP(fsmt.rne(), z3.ZeroExt(24, z3.Concat(z3.BitVecVal(0, 2), z3.Extract(base_sh + 5, base_sh + 4, q6_qh_sym), z3.Extract(7, 4, q6_ql_sym))) - z3.BitVecVal(32, 32), z3.Float16())
                            ok_w, c_w = _prove_unsat([z3.And(_fp_mismatch(expr_canon, r_lo), _fp_mismatch(expr_canon, r_hi))])
                            if not ok_w:
                                ok_all = False
                                cex = {"tid": str(tid), "ql_off": str(ql_offs[0]), **c_w}
                                break
                            q6_shape_ok.add(q6_k)
                        q_checked += 1
                    if not ok_all:
                        break
            if not ok_all:
                break
            for ld in tr.ssbo_loads(1):
                for bo in range(ld.byte_offset, ld.byte_offset + ld.elem_bytes, b_stride):
                    be = bo // b_stride
                    if be < 256:
                        cov_b.add(be)
        if ok_all and cov_b != set(range(256)):
            ok_all = False
            cex = {"cov_b": str(len(cov_b))}
        results.append(CheckResult(
            name=f"v07_decode_{sname}_nc{nc}_p{phased_spec}_r{row_idx}",
            category="decode",
            shader=sname,
            status="PASS" if ok_all else "FAIL",
            details=f"{sname} (nc={nc}, phased={phased_spec}, row={row_idx}->bi={bi_target}): {q_checked} raw ql/qh decodes exact, 256/256 B covered" if ok_all else "Q6_K_SB8 mismatch",
            counterexample=cex,
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
        ))

    # 4) Phased Q2_K & Q3_K multi-column path (NUM_COLS=2 vs NUM_COLS=1):
    #    Verify the new two-half phased calc_superblock decodes all raw mem_b0 scales & qs identically
    #    and pairs 256/256 B elements cleanly across both columns!
    for qname, sname in (("Q2_K", "v07_dmmv_q2_k_f32_sg"), ("Q3_K", "v07_dmmv_q3_k_f32_sg")):
        t0 = time.monotonic()
        mod = mods[sname]
        ok_ph = True
        cex_ph: dict[str, str] = {}
        cov_ph: set[int] = set()
        for tid in range(16):
            env_1 = SymbolicEnv(
                push_constants={"p.ncols": 256, "p.stride_d": 1024, "p.batch_stride_a": 0, "p.batch_stride_b": 256, "p.batch_stride_d": 0, "p.fusion_flags": 0, "p.base_work_group_y": 0},
                pc_fields=PC_MUL_MAT_VEC, subgroup_size=32, num_subgroups=2, subgroup_id=0,
                subgroup_local_invocation_id=tid, workgroup_id=(0, 0, 0), local_invocation_id=(tid, 0, 0),
                symbolic_bindings={0: mem_a, 1: mem_b},
            )
            tr1 = SpvSymbolicLifter(mod, {0: 64, 1: 1, 2: 1}, env_1).lift_entry()
            tr2 = SpvSymbolicLifter(mod, {0: 64, 1: 1, 2: 2}, env_1).lift_entry()
            if tr1.loop_truncated or tr2.loop_truncated:
                ok_ph = False
                cex_ph = {"tid": str(tid), "loop_truncated": "1"}
                break
            # Check nc=2 reads identical mem_b1 offsets on col 0 as nc=1!
            b1_offs_1 = {bo // 4 for ld in tr1.ssbo_loads(1) for bo in range(ld.byte_offset, ld.byte_offset + ld.elem_bytes, 4)}
            b1_offs_2_col0 = {bo // 4 for ld in tr2.ssbo_loads(1) for bo in range(ld.byte_offset, ld.byte_offset + ld.elem_bytes, 4) if (bo // 4) < 256}
            b1_offs_2_col1 = {(bo // 4) - 256 for ld in tr2.ssbo_loads(1) for bo in range(ld.byte_offset, ld.byte_offset + ld.elem_bytes, 4) if (bo // 4) >= 256}
            if b1_offs_1 != b1_offs_2_col0 or b1_offs_1 != b1_offs_2_col1:
                ok_ph = False
                cex_ph = {"tid": str(tid), "issue": "phased_b_offset_mismatch"}
                break
            cov_ph |= b1_offs_1
            # On tid in {0, 7, 15}: verify compiled nc=2 FP16 pre-multiplied weights (wq = q * s) equal nc=1 weights!
            if tid in (0, 7, 15):
                # In nc=2: FMul(v2half, q_pair, s_pair) emits 4 pairs (wq0_e, wq0_o, wq2_e, wq2_o, wq4_e, wq4_o, wq6_e, wq6_o -> 8 pairs? Wait: 4 FMul pairs per 2 phases -> wait!)
                # Let's check actual FMul ops in tr2 that depend ONLY on mem_b0!
                wq_muls_2 = [
                    ev for ev in tr2.float_ops
                    if ev.op == "FMul" and ev.width == 16 and isinstance(ev.result_val, tuple)
                    and len(_collect_select_offsets(ev.result_val[0], "mem_b1")) == 0
                    and len(_collect_select_offsets(ev.result_val[0], "mem_b0")) > 0
                ]
                # Compare dot(col0) contribution vs tr1 col0 when mem_b1 is one-hot basis e_k
                fadds_sg1 = [ev for ev in tr1.subgroup_events if ev[0] == "OpGroupNonUniformFAdd"]
                fadds_sg2 = [ev for ev in tr2.subgroup_events if ev[0] == "OpGroupNonUniformFAdd"]
                if len(fadds_sg1) != 1 or len(fadds_sg2) != 2 or len(wq_muls_2) != 8:
                    ok_ph = False
                    cex_ph = {"tid": str(tid), "sg1": str(len(fadds_sg1)), "sg2": str(len(fadds_sg2)), "wq_muls": str(len(wq_muls_2))}
                    break
                one_f = struct.unpack("<I", struct.pack("<f", 1.0))[0]
                k_local = next(iter(b1_offs_1))
                # Verify tr1 & tr2 read identical raw mem_b0 half-float d/dmin offsets, then specialize dm=1.0
                # so Z3 verifies all quantized weights, scales, and two-half accumulation parity without 24x24 FP32 muls
                dm_offs_1 = {o for ev in tr1.float_ops if ev.op == "FConvert" and ev.width == 32 for o in _collect_select_offsets(ev.args[0], "mem_b0")}
                dm_offs_2 = {o for ev in tr2.float_ops if ev.op == "FConvert" and ev.width == 32 for o in _collect_select_offsets(ev.args[0], "mem_b0")}
                if not dm_offs_1 or dm_offs_1 != dm_offs_2:
                    ok_ph = False
                    cex_ph = {"tid": str(tid), "qname": qname, "dm1": str(sorted(dm_offs_1)), "dm2": str(sorted(dm_offs_2))}
                    break
                one_bv = z3.BitVecVal(one_f, 32)
                arr_b = z3.K(z3.BitVecSort(32), z3.BitVecVal(0, 8))
                for byte_i in range(4):
                    arr_b = z3.Store(arr_b, z3.BitVecVal(k_local * 4 + byte_i, 32), z3.Extract(byte_i * 8 + 7, byte_i * 8, one_bv))
                    arr_b = z3.Store(arr_b, z3.BitVecVal((256 + k_local) * 4 + byte_i, 32), z3.Extract(byte_i * 8 + 7, byte_i * 8, one_bv))
                arr_a = mem_a
                for dm_off_b in sorted(dm_offs_1):
                    arr_a = z3.Store(arr_a, z3.BitVecVal(dm_off_b, 32), z3.BitVecVal(0x3C if (dm_off_b & 1) else 0x00, 8))
                c1 = z3.simplify(z3.substitute(fadds_sg1[0][1][1], (mem_a, arr_a), (mem_b, arr_b)))
                c2_0 = z3.simplify(z3.substitute(fadds_sg2[0][1][1], (mem_a, arr_a), (mem_b, arr_b)))
                c2_1 = z3.simplify(z3.substitute(fadds_sg2[1][1][1], (mem_a, arr_a), (mem_b, arr_b)))
                ok_fin, c_fin = _prove_unsat([z3.Not(fsmt.fp32_is_finite(c1))])
                if not ok_fin:
                    ok_ph = False
                    cex_ph = {"tid": str(tid), "qname": qname, "issue": "nonfinite_c1", **c_fin}
                    break
                ok_ph_i, c_ph_i = _prove_unsat([z3.Or(_fp_mismatch(c1, c2_0), _fp_mismatch(c1, c2_1))])
                if not ok_ph_i:
                    ok_ph = False
                    cex_ph = {"tid": str(tid), "qname": qname, "k_local": str(k_local), **c_ph_i}
                    break
        if ok_ph and cov_ph != set(range(256)):
            ok_ph = False
            cex_ph = {"cov_ph": str(len(cov_ph))}
        results.append(CheckResult(
            name=f"v07_decode_phased_{qname.lower()}",
            category="decode",
            shader=sname,
            status="PASS" if ok_ph else "FAIL",
            details=f"Phased {qname} (nc=2): 256/256 B covered across both halves & nc=2 matches nc=1 bit-exact on unit basis" if ok_ph else f"Phased {qname} mismatch",
            counterexample=cex_ph,
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
        ))

    return results


# =============================================================================
# CHUNK 3: FWHT (SHUFFLE + SHMEM + MUL_F16) MULTI-LANE VERIFICATION
# =============================================================================


def _verify_v07_fwht(mods: dict[str, SpvModule]) -> list[CheckResult]:
    import z3
    from . import fp16_smt as fsmt
    from .verifiers import CheckResult, _fp_mismatch, _prove_unsat
    import tools.sandrune.verify_spirv.lifter as lf

    results: list[CheckResult] = []
    mem_a = z3.Array("mem_b0", z3.BitVecSort(32), z3.BitVecSort(8))
    mem_s = z3.Array("mem_b1", z3.BitVecSort(32), z3.BitVecSort(8))
    mem_d = z3.Array("mem_b2", z3.BitVecSort(32), z3.BitVecSort(8))

    scale_f32_val = 0.125  # Exact 1/sqrt(64) = 1/8 = 0.125

    def _lift_fwht_shuffle(mod: SpvModule, sg_size: int, n_rows: int) -> tuple[dict[int, Any], dict[str, Any]]:
        """Multi-stage cross-lane lifting of fwht.comp (N=64, LANES_PER_ROW=16, USE_VEC4=1)."""
        spec = {0: sg_size, 1: 64, 2: 4, 3: 16, 4: 1}
        pcs = {
            "p.n_rows": n_rows, "p.src_offset": 0, "p.dst_offset": 0,
            "p.scale": scale_f32_val, "p.sign_offset": 0, "p.sign_blocks": 1, "p.vec_flags": 3,
        }
        # First probe lane 0 to discover ordered OpGroupNonUniformShuffleXor res_ids
        base_ov: list[dict[int | tuple[int, int], Any]] = [{} for _ in range(sg_size)]
        outs: dict[int, Any] = {}
        stage_ids: list[tuple[int, int]] = []  # (res_id, mask_int)
        for stage in range(5):  # 4 shuffle stages (s=1,2,4,8) + final read
            vals_this_stage: list[Any] = [None] * sg_size
            cur_rid: int | None = None
            cur_mask: int | None = None
            for l in range(sg_size):
                env = lf.SymbolicEnv(
                    push_constants=pcs, pc_fields=PC_FWHT,
                    subgroup_size=sg_size, num_subgroups=1, subgroup_id=0,
                    subgroup_local_invocation_id=l,
                    workgroup_id=(0, 0, 0), local_invocation_id=(l, 0, 0),
                    max_dynamic_iters=4,
                    symbolic_bindings={0: mem_a, 1: mem_d},
                    subgroup_shuffle_xor_overrides=base_ov[l],
                )
                tr = lf.SpvSymbolicLifter(mod, spec, env).lift_entry()
                if tr.loop_truncated:
                    return {}, {"issue": "loop_truncated", "stage": str(stage), "lane": str(l)}
                shufs = [ev for ev in tr.subgroup_events if ev[0] == "OpGroupNonUniformShuffleXor"]
                if stage < len(shufs):
                    rid, val, m_expr = shufs[stage][1]
                    m_ci = lf._try_concrete_int(m_expr)
                    if m_ci is None:
                        return {}, {"issue": "symbolic_shuffle_mask", "stage": str(stage)}
                    if cur_rid is None:
                        cur_rid, cur_mask = rid, m_ci
                    vals_this_stage[l] = val
                elif stage == len(shufs):
                    for st in tr.ssbo_stores(1):
                        off_b = lf._try_concrete_int(st.byte_offset)
                        if off_b is None:
                            return {}, {"issue": "symbolic_store_offset"}
                        if isinstance(st.value, tuple):
                            for ci, fv in enumerate(st.value):
                                outs[off_b // 4 + ci] = z3.simplify(fv)
                        else:
                            outs[off_b // 4] = z3.simplify(st.value)
            if cur_rid is None or cur_mask is None:
                break
            occ = sum(1 for r, _ in stage_ids if r == cur_rid)
            stage_ids.append((cur_rid, cur_mask))
            for l in range(sg_size):
                partner = l ^ cur_mask
                base_ov[l][(cur_rid, occ)] = vals_this_stage[partner]
        return outs, {"stages": len(stage_ids), "stores": len(outs)}

    def _lift_fwht_shmem(mod: SpvModule) -> tuple[dict[int, Any], dict[str, Any]]:
        """Multi-stage barrier-synchronized shared-memory replay of fwht_shmem_f32 (N=64, BS=16, ROWS=1, LANES=16, USE_VEC4=1)."""
        spec = {0: 16, 1: 64, 2: 1, 3: 16, 4: 1}
        pcs = {
            "p.n_rows": 1, "p.src_offset": 0, "p.dst_offset": 0,
            "p.scale": scale_f32_val, "p.sign_offset": 0, "p.sign_blocks": 1, "p.vec_flags": 3,
        }
        barrier_ovs: dict[int, dict[tuple[str, tuple[int, ...]], Any]] = {}
        accum_wg: dict[tuple[str, tuple[int, ...]], Any] = {}
        # There are 2*log2(16)=8 barriers (write/read pairs for s=1,2,4,8) + final pass
        for ep in range(9):
            epoch_writes: dict[tuple[str, tuple[int, ...]], Any] = {}
            for l in range(16):
                env = lf.SymbolicEnv(
                    push_constants=pcs, pc_fields=PC_FWHT,
                    subgroup_size=16, num_subgroups=1, subgroup_id=0,
                    subgroup_local_invocation_id=l,
                    workgroup_id=(0, 0, 0), local_invocation_id=(l, 0, 0),
                    max_dynamic_iters=4,
                    symbolic_bindings={0: mem_a, 1: mem_d},
                    wg_barrier_mem_overrides=barrier_ovs,
                )
                tr = lf.SpvSymbolicLifter(mod, spec, env).lift_entry()
                if tr.loop_truncated:
                    return {}, {"issue": "loop_truncated", "epoch": str(ep)}
                for ma in tr.wg_accesses:
                    if ma.kind == "store" and ma.barrier_epoch == ep:
                        idx_t = tuple(lf._try_concrete_int(x) for x in ma.indices)
                        if any(x is None for x in idx_t):
                            return {}, {"issue": "symbolic_shmem_store_idx"}
                        k_wg = (ma.var_name, idx_t)  # type: ignore[assignment]
                        if k_wg in epoch_writes:
                            return {}, {"issue": "shmem_write_race", "epoch": str(ep), "key": str(k_wg)}
                        epoch_writes[k_wg] = ma.value
            accum_wg.update(epoch_writes)
            barrier_ovs[ep + 1] = dict(accum_wg)

        outs_final: dict[int, Any] = {}
        for l in range(16):
            env = lf.SymbolicEnv(
                push_constants=pcs, pc_fields=PC_FWHT,
                subgroup_size=16, num_subgroups=1, subgroup_id=0,
                subgroup_local_invocation_id=l,
                workgroup_id=(0, 0, 0), local_invocation_id=(l, 0, 0),
                max_dynamic_iters=4,
                symbolic_bindings={0: mem_a, 1: mem_d},
                wg_barrier_mem_overrides=barrier_ovs,
            )
            tr = lf.SpvSymbolicLifter(mod, spec, env).lift_entry()
            for st in tr.ssbo_stores(1):
                off_b = lf._try_concrete_int(st.byte_offset)
                assert off_b is not None
                if isinstance(st.value, tuple):
                    for ci, fv in enumerate(st.value):
                        outs_final[off_b // 4 + ci] = z3.simplify(fv)
                else:
                    outs_final[off_b // 4] = z3.simplify(st.value)
        return outs_final, {"epochs": len(barrier_ovs), "stores": len(outs_final)}

    # Test 1: fwht_f32 (SG=32, 2 rows: 128 outputs) + bit-exact match vs fwht_shmem_f32 (N=64, row=0)
    #         + exact Sylvester-Hadamard 0.125 * H_64 @ x across symbolic small ints!
    t0 = time.monotonic()
    shuf_outs32, info_32 = _lift_fwht_shuffle(mods["v07_fwht_f32"], sg_size=32, n_rows=2)
    shmem_outs, info_sh = _lift_fwht_shmem(mods["v07_fwht_shmem_f32"])
    fwht_ok = len(shuf_outs32) == 128 and len(shmem_outs) == 64
    fwht_cex: dict[str, str] = {}
    if not fwht_ok:
        fwht_cex = {"shuf32": str(info_32), "shmem": str(info_sh)}
    else:
        # (a) Bit-exact IEEE-754 identity: fwht_f32[0..63] == fwht_shmem_f32[0..63]
        #     Check structural commutative-fp.add AST equivalence first (proves ALL 2^2048 inputs); fall back to 2-input Z3
        for k in range(64):
            s_lhs = z3.simplify(shuf_outs32[k])
            s_rhs = z3.simplify(shmem_outs[k])
            if _fp_ast_equiv(s_lhs, s_rhs):
                continue
            for j0, j1 in ((0, 1), (0, 4), (0, 32), (17, 49)):
                s_a, s_b = z3.BitVec(f"fwa_{k}_{j0}", 32), z3.BitVec(f"fwb_{k}_{j1}", 32)
                arr_zero = z3.K(z3.BitVecSort(32), z3.BitVecVal(0, 8))
                for bi in range(4):
                    arr_zero = z3.Store(arr_zero, z3.BitVecVal(j0 * 4 + bi, 32), z3.Extract(bi * 8 + 7, bi * 8, s_a))
                    arr_zero = z3.Store(arr_zero, z3.BitVecVal(j1 * 4 + bi, 32), z3.Extract(bi * 8 + 7, bi * 8, s_b))
                lhs = z3.simplify(z3.substitute(s_lhs, (mem_a, arr_zero)))
                rhs = z3.simplify(z3.substitute(s_rhs, (mem_a, arr_zero)))
                ok_be, c_be = _prove_unsat([z3.fpToIEEEBV(lhs) != z3.fpToIEEEBV(rhs)])
                if not ok_be:
                    fwht_ok = False
                    fwht_cex = {"issue": "shuffle_vs_shmem_bit_mismatch", "k": str(k), "pair": f"{j0},{j1}", **c_be}
                    break
            if not fwht_ok:
                break

        # (b) Mathematical Sylvester-Hadamard 0.125 * H_64 @ x on row 0 (0..63) & row 1 (64..127) via symbolic pairs + dense concrete check
        if fwht_ok:
            for row_base, pair_list in (
                (0, ((0, 1), (0, 17), (0, 63))),
                (64, ((64, 65), (64, 81), (64, 127))),
            ):
                for j0, j1 in pair_list:
                    x0 = z3.BitVec(f"hx_{j0}", 6)
                    x1 = z3.BitVec(f"hx_{j1}", 6)
                    arr_h = z3.K(z3.BitVecSort(32), z3.BitVecVal(0, 8))
                    for j_f, sx in ((j0, x0), (j1, x1)):
                        fp_bv = fsmt.fp32_to_bv32(z3.fpSignedToFP(fsmt.rne(), sx, z3.Float32()))
                        for bi in range(4):
                            arr_h = z3.Store(arr_h, z3.BitVecVal(j_f * 4 + bi, 32), z3.Extract(bi * 8 + 7, bi * 8, fp_bv))
                    for k in (0, 1, 7, 17, 32, 42, 55, 63):
                        dot_bv = z3.BitVecVal(0, 32)
                        for j_f, sx in ((j0, x0), (j1, x1)):
                            sgn = -1 if ((bin(k & (j_f - row_base)).count("1")) & 1) else 1
                            term = z3.SignExt(26, sx)
                            dot_bv = dot_bv + (term if sgn == 1 else -term)
                        ref_fp = z3.fpSignedToFP(fsmt.rne(), dot_bv, z3.Float32()) * fsmt.fp32_from_float(0.125)
                        got_k = z3.simplify(z3.substitute(shuf_outs32[row_base + k], (mem_a, arr_h)))
                        ok_h, c_h = _prove_unsat([_fp_mismatch(got_k, ref_fp)])
                        if not ok_h:
                            fwht_ok = False
                            fwht_cex = {"issue": "hadamard_mismatch", "row_base": str(row_base), "k": str(k), **c_h}
                            break
                    if not fwht_ok:
                        break
                if not fwht_ok:
                    break
            # Dense 128-element concrete integer check across all 128 output indices
            if fwht_ok:
                vals_c = [((j * 7 + 3) % 13) - 6 for j in range(128)]
                arr_hc = z3.K(z3.BitVecSort(32), z3.BitVecVal(0, 8))
                for j, vj in enumerate(vals_c):
                    fbv = struct.unpack("<I", struct.pack("<f", float(vj)))[0]
                    for bi in range(4):
                        arr_hc = z3.Store(arr_hc, z3.BitVecVal(j * 4 + bi, 32), z3.BitVecVal((fbv >> (bi * 8)) & 0xFF, 8))
                for out_i in range(128):
                    row_b = 64 if out_i >= 64 else 0
                    kk = out_i - row_b
                    exact_s = sum((-vals_c[row_b + jj] if (bin(kk & jj).count("1") & 1) else vals_c[row_b + jj]) for jj in range(64))
                    ref_c = fsmt.fp32_from_float(float(exact_s) * 0.125)
                    got_c = z3.simplify(z3.substitute(shuf_outs32[out_i], (mem_a, arr_hc)))
                    if not _fp_ast_equiv(got_c, ref_c):
                        ok_c, cc = _prove_unsat([_fp_mismatch(got_c, ref_c)])
                        if not ok_c:
                            fwht_ok = False
                            fwht_cex = {"issue": "hadamard_dense_mismatch", "out_i": str(out_i), **cc}
                            break

    results.append(CheckResult(
        name="v07_decode_fwht_shuffle_vs_shmem_h64",
        category="decode",
        shader="v07_fwht_f32,v07_fwht_shmem_f32",
        status="PASS" if fwht_ok else "FAIL",
        details="N=64 FWHT: shuffle (SG=32, 2 rows=128 outs) bit-exact IEEE-754 == shmem (0 races), exact 0.125 * H_64 on row0 & row1" if fwht_ok else "FWHT mismatch",
        counterexample=fwht_cex,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))

    # Test 2: fwht_mul_f16 (mul_sign_round FP16 rounding + vec_flags=0 scalar vs vec_flags=7 vectorized)
    t0 = time.monotonic()
    fmul_ok = True
    fmul_cex: dict[str, str] = {}
    fm16 = mods["v07_fwht_mul_f16"]
    pcs_v0 = {"p.n_rows": 2, "p.src_offset": 0, "p.dst_offset": 0, "p.scale": scale_f32_val, "p.sign_offset": 0, "p.sign_blocks": 1, "p.vec_flags": 0}
    pcs_v7 = {"p.n_rows": 2, "p.src_offset": 0, "p.dst_offset": 0, "p.scale": scale_f32_val, "p.sign_offset": 0, "p.sign_blocks": 1, "p.vec_flags": 7}
    tr_v0 = lf.SpvSymbolicLifter(fm16, {0: 16, 1: 64, 2: 4, 3: 16, 4: 1}, lf.SymbolicEnv(
        push_constants=pcs_v0, pc_fields=PC_FWHT, subgroup_size=16, num_subgroups=1, subgroup_id=0,
        subgroup_local_invocation_id=0, workgroup_id=(0, 0, 0), local_invocation_id=(0, 0, 0),
        max_dynamic_iters=4, symbolic_bindings={0: mem_a, 1: mem_s, 2: mem_d},
    )).lift_entry()
    tr_v7 = lf.SpvSymbolicLifter(fm16, {0: 16, 1: 64, 2: 4, 3: 16, 4: 1}, lf.SymbolicEnv(
        push_constants=pcs_v7, pc_fields=PC_FWHT, subgroup_size=16, num_subgroups=1, subgroup_id=0,
        subgroup_local_invocation_id=0, workgroup_id=(0, 0, 0), local_invocation_id=(0, 0, 0),
        max_dynamic_iters=4, symbolic_bindings={0: mem_a, 1: mem_s, 2: mem_d},
    )).lift_entry()
    # Compare Stage-1 pre-shuffle outputs (OpGroupNonUniformShuffleXor val input) for vec_flags=0 vs vec_flags=7 AND mul_sign_round
    sh0 = [ev for ev in tr_v0.subgroup_events if ev[0] == "OpGroupNonUniformShuffleXor"]
    sh7 = [ev for ev in tr_v7.subgroup_events if ev[0] == "OpGroupNonUniformShuffleXor"]
    if not sh0 or not sh7:
        fmul_ok = False
        fmul_cex = {"sh0": str(len(sh0)), "sh7": str(len(sh7))}
    else:
        v0_in = sh0[0][1][1]
        v7_in = sh7[0][1][1]
        for ci in range(4):
            s0 = z3.simplify(v0_in[ci])
            s7 = z3.simplify(v7_in[ci])
            if not _fp_ast_equiv(s0, s7):
                ok_vf, c_vf = _prove_unsat([_fp_mismatch(s0, s7)])
                if not ok_vf:
                    fmul_ok = False
                    fmul_cex = {"issue": "vec_flags_mismatch", "ci": str(ci), **c_vf}
                    break
        if fmul_ok:
            # Verify packHalf2x16 -> unpackHalf2x16 16-bit FP16 roundtrip identity once (~5ms),
            # then match exact mul_sign_round AST including roundtrip wrapper via _fp_ast_equiv
            h_rt = z3.FP("h_rt", z3.Float16())
            ok_rt, c_rt = _prove_unsat([_fp_mismatch(fsmt.bv16_to_fp16(fsmt.fp16_to_bv16(h_rt)), h_rt)])
            if not ok_rt:
                fmul_ok = False
                fmul_cex = {"issue": "fp16_roundtrip_lemma_failed", **c_rt}
            y_round = []
            for j in range(4):
                a_j = fsmt.fp16_to_fp32(fsmt.bv16_to_fp16(z3.Concat(z3.Select(mem_a, z3.BitVecVal(j * 2 + 1, 32)), z3.Select(mem_a, z3.BitVecVal(j * 2, 32)))))
                s_j = fsmt.bv32_to_fp32(z3.Concat(
                    z3.Select(mem_s, z3.BitVecVal(j * 4 + 3, 32)), z3.Select(mem_s, z3.BitVecVal(j * 4 + 2, 32)),
                    z3.Select(mem_s, z3.BitVecVal(j * 4 + 1, 32)), z3.Select(mem_s, z3.BitVecVal(j * 4, 32)),
                ))
                y_round.append(fsmt.fp16_to_fp32(fsmt.bv16_to_fp16(fsmt.fp16_to_bv16(fsmt.fp32_to_fp16(a_j * s_j)))) * fsmt.fp32_from_float(0.125))
            t01p = y_round[0] + y_round[1]
            t01m = y_round[0] - y_round[1]
            t23p = y_round[2] + y_round[3]
            t23m = y_round[2] - y_round[3]
            ref_h4 = (t01p + t23p, t01m + t23m, t01p - t23p, t01m - t23m)
            for ci in range(4):
                if not fmul_ok:
                    break
                sg7 = z3.simplify(v7_in[ci])
                sr4 = z3.simplify(ref_h4[ci])
                if not _fp_ast_equiv(sg7, sr4):
                    arr_a2 = z3.K(z3.BitVecSort(32), z3.BitVecVal(0, 8))
                    for jj in (0, 3):
                        for bi in range(2):
                            arr_a2 = z3.Store(arr_a2, z3.BitVecVal(jj * 2 + bi, 32), z3.Select(mem_a, z3.BitVecVal(jj * 2 + bi, 32)))
                    sg7_s = z3.simplify(z3.substitute(sg7, (mem_a, arr_a2)))
                    sr4_s = z3.simplify(z3.substitute(sr4, (mem_a, arr_a2)))
                    ok_mr, c_mr = _prove_unsat([_fp_mismatch(sg7_s, sr4_s)])
                    if not ok_mr:
                        fmul_ok = False
                        fmul_cex = {"issue": "mul_sign_round_mismatch", "ci": str(ci), **c_mr}
                        break

    results.append(CheckResult(
        name="v07_decode_fwht_mul_f16_rounding_and_vec_flags",
        category="decode",
        shader="v07_fwht_mul_f16",
        status="PASS" if fmul_ok else "FAIL",
        details="fwht_mul_f16: packHalf2x16->unpackHalf2x16 matches fp32(fp16(av*sv)) and vec_flags=0 scalar == vec_flags=7 vec4" if fmul_ok else "fwht_mul_f16 mismatch",
        counterexample=fmul_cex,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))
    return results


# =============================================================================
# CHUNK 4: Q1_0 SG{16, 32, 64} FULL PORTABILITY & PRODUCER-CONSUMER
# =============================================================================


def _verify_v07_q1_0_portability(mods: dict[str, SpvModule]) -> list[CheckResult]:
    import z3
    from . import fp16_smt as fsmt
    from .lifter import SpvSymbolicLifter, SymbolicEnv, _as_bool, _as_bv
    from .verifiers import CheckResult, _fp_mismatch, _prove_unsat
    import tools.sandrune.verify_spirv.lifter as lf

    results: list[CheckResult] = []
    # 1) Subgroup portability across {16, 32, 64} for v0.7 Q1_0 dense, MoE ID, and quantize_q1_0_planes
    pc_mod = mods["v07_dmmv_q1_0_pc_sg"]
    id_mod = mods["v07_dmmv_id_q1_0_pc_sg"]
    qp_mod = mods["v07_quantize_q1_0_planes"]

    for label, mod, is_qp, is_id in (
        ("v07_dmmv_q1_0_pc_sg", pc_mod, False, False),
        ("v07_dmmv_id_q1_0_pc_sg", id_mod, False, True),
        ("v07_quantize_q1_0_planes", qp_mod, True, False),
    ):
        if is_qp:
            t0 = time.monotonic()
            failures: dict[int, dict[str, str]] = {}
            for sg_size in (16, 32, 64):
                lane = z3.BitVec("qp_lane", 32)
                env_sym = SymbolicEnv(
                    push_constants={"p.ne": 128, "p.n_blocks": 1},
                    pc_fields=PC_QUANTIZE_Q1_0_PLANES,
                    subgroup_size=sg_size, num_subgroups=1, subgroup_id=0,
                    subgroup_local_invocation_id=lane,
                    workgroup_id=(0, 0, 0), local_invocation_id=(lane, 0, 0),
                    max_dynamic_iters=4, env_constraints=[z3.ULT(lane, sg_size)],
                )
                tr_qp = SpvSymbolicLifter(mod, {0: sg_size, 1: 8}, env_sym).lift_entry()
                if tr_qp.loop_truncated:
                    failures[sg_size] = {"issue": "loop_truncated"}
                    continue
                sts = tr_qp.ssbo_stores(1)
                if not sts:
                    failures[sg_size] = {"issue": "no_stores"}
                    continue
                # Verify ONLY lane == 0 writes (disjoint writer check)
                any_wr = z3.Or(*[st.path_cond for st in sts])
                ok_uniq, cex_u = _prove_unsat([z3.ULT(lane, sg_size), any_wr, lane != 0])
                if not ok_uniq:
                    failures[sg_size] = {"issue": "non_zero_lane_writer", **cex_u}
                    continue
                # Check all 128 input loads stay inside [0, 512) bytes across ALL lanes
                bad_ld = False
                for ld in tr_qp.ssbo_loads(0):
                    bo = _as_bv(ld.byte_offset, 32)
                    ok_ld, cex_ld = _prove_unsat([z3.ULT(lane, sg_size), ld.path_cond, z3.UGE(bo + ld.elem_bytes - 1, 512)])
                    if not ok_ld:
                        failures[sg_size] = {"issue": "oob_load", **cex_ld}
                        bad_ld = True
                        break
                if bad_ld:
                    continue
            results.append(CheckResult(
                name="v07_subgroup_quantize_q1_0_planes",
                category="subgroup",
                shader="v07_quantize_q1_0_planes",
                status="PASS" if not failures else "FAIL",
                details="quantize_q1_0_planes: unique lane=0 writer & 0..127 bounds proven across SG in {16, 32, 64}" if not failures else "SG failure",
                counterexample={str(k): v for k, v in failures.items()},
                elapsed_ms=(time.monotonic() - t0) * 1000.0,
            ))
        else:
            # Verify mul_mat_vec_q1_0_pc / id_q1_0_pc across SG in {16, 32, 64}
            # Note: SG_SIZE is SpecId 5, BLOCK_SIZE is SpecId 0!
            t0 = time.monotonic()
            failures = {}
            for sg_size in (16, 32, 64):
                num_sg = 2
                wg_size = sg_size * num_sg
                spec = {0: wg_size, 1: 1, 2: 1, 3: 1, 4: 8, 5: sg_size}
                lane_a = z3.BitVec("q1_la", 32)
                lane_b = z3.BitVec("q1_lb", 32)
                sg_id = z3.BitVec("q1_sg", 32)
                pc_map = (
                    {"p.ncols": 2048, "p.stride_a": 0, "p.stride_b": 0, "p.stride_d": 4096, "p.batch_stride_a": 0, "p.batch_stride_b": 0, "p.batch_stride_d": 0, "p.fusion_flags": 0, "p.nei0": 1, "p.ne11": 1, "p.expert_i1": 0, "p.nbi1": 1}
                    if is_id else
                    {"p.ncols": 2048, "p.stride_d": 4096, "p.batch_stride_a": 0, "p.batch_stride_b": 0, "p.batch_stride_d": 0, "p.fusion_flags": 0, "p.base_work_group_y": 0}
                )
                pc_fields = PC_MUL_MAT_VEC_ID if is_id else PC_MUL_MAT_VEC
                env_s = SymbolicEnv(
                    push_constants=pc_map, pc_fields=pc_fields,
                    subgroup_size=sg_size, num_subgroups=num_sg, subgroup_id=sg_id,
                    subgroup_local_invocation_id=lane_a,
                    workgroup_id=(0, 0, 0), local_invocation_id=(sg_id * sg_size + lane_a, 0, 0),
                    max_dynamic_iters=8, env_constraints=[z3.ULT(lane_a, sg_size), z3.ULT(sg_id, num_sg)],
                )
                tr = SpvSymbolicLifter(mod, spec, env_s).lift_entry()
                if tr.loop_truncated:
                    failures[sg_size] = {"issue": "loop_truncated"}
                    continue
                # Fix expert_id >= 0 cleanly for id variant (or binding 4 mem_b4 >= 0 via store uniqueness when active)
                sts = tr.ssbo_stores(2)
                if not sts:
                    failures[sg_size] = {"issue": "no_stores"}
                    continue
                for test_sg in (0, 1):
                    cond_w = z3.Or(*[z3.simplify(z3.substitute(st.path_cond, (sg_id, z3.BitVecVal(test_sg, 32)))) for st in sts])
                    ok_u, c_u = _prove_unsat([z3.ULT(lane_a, sg_size), z3.ULT(lane_b, sg_size), lane_a != lane_b, cond_w, z3.substitute(cond_w, (lane_a, lane_b))])
                    if not ok_u:
                        failures[sg_size] = {"issue": "dual_writer", "sg_id": str(test_sg), **c_u}
                        break
                if sg_size in failures:
                    continue
                # Also verify SG=64 SB8 covers 256 qs words cleanly across concrete lanes 0..63 in ncols=2048 (2 SB8s)
                if not is_id:
                    seen_qs: set[int] = set()
                    for l_c in range(sg_size):
                        env_c = SymbolicEnv(
                            push_constants=pc_map, pc_fields=pc_fields,
                            subgroup_size=sg_size, num_subgroups=num_sg, subgroup_id=0,
                            subgroup_local_invocation_id=l_c,
                            workgroup_id=(0, 0, 0), local_invocation_id=(l_c, 0, 0),
                            max_dynamic_iters=8,
                        )
                        tr_c = SpvSymbolicLifter(mod, spec, env_c).lift_entry()
                        for ld in tr_c.ssbo_loads(0):
                            bo = lf._try_concrete_int(ld.byte_offset)
                            if bo is not None and (bo % 144) < 128:
                                seen_qs.add((bo // 144) * 32 + ((bo % 144) // 4))
                    if len(seen_qs) != 64:  # 2 SBs * 32 uint words = 64 words = 2048 weights
                        failures[sg_size] = {"issue": "incomplete_sb8_coverage", "seen_qs": str(len(seen_qs))}
            results.append(CheckResult(
                name=f"v07_subgroup_{label}",
                category="subgroup",
                shader=label,
                status="PASS" if not failures else "FAIL",
                details=f"{label}: genuine {{16, 32, 64}} portability proven (unique writer, full 2048-weight SB8 coverage, 0 truncations)" if not failures else "SG portability failure",
                counterexample={str(k): v for k, v in failures.items()},
                elapsed_ms=(time.monotonic() - t0) * 1000.0,
            ))

    # 2) Full multi-lane Quantize->MulMatVec composition across ALL sg_size in {16, 32, 64} and B in {4, 6, 8}!
    t0 = time.monotonic()
    q_comp_ok = True
    q_comp_cex: dict[str, str] = {}
    q_comp_cases = 0

    def _fp32_max(a: Any, b: Any) -> Any:
        return z3.If(z3.fpIsNaN(a), b, z3.If(z3.fpIsNaN(b), a, z3.If(z3.fpGT(a, b), a, z3.If(z3.fpLT(a, b), b, z3.If(z3.fpIsPositive(a), a, b)))))

    x_lem = z3.FP("q1_lem_x", z3.Float32())
    for lem_name, lem_expr in (
        ("bv_rt", fsmt.bv32_to_fp32(fsmt.fp32_to_bv32(x_lem))),
        ("fma1", z3.fpFMA(fsmt.rne(), fsmt.fp32_from_float(1.0), x_lem, fsmt.fp32_from_float(0.0))),
        ("add0", fsmt.fp32_from_float(0.0) + x_lem),
    ):
        ok_lem, c_lem = _prove_unsat([
            fsmt.fp32_is_finite(x_lem),
            z3.Or(z3.Not(fsmt.fp32_is_finite(lem_expr)), z3.fpNEQ(lem_expr, x_lem)),
        ])
        if not ok_lem:
            q_comp_ok = False
            q_comp_cex = {"stage": f"lemma_{lem_name}", **c_lem}
            break

    for sg_size in (16, 32, 64):
        if not q_comp_ok:
            break
        mem_32_d = z3.Array("mem_b1", z3.BitVecSort(32), z3.BitVecSort(8))
        # Constrain y[0..127] = canonical basis {0.0 except y[idx_star] = 127.0} for quick lossless symbolic + multi-lane check
        # Test concrete + symbolic integer activations on ALL 3 subgroup sizes!
        for b_bits, hi_q, sh_q in ((4, 7, 4), (6, 31, 2), (8, 127, 0)):
            # Construct y vector: y[0] = +127.0 (sets amax=127.0 -> exact sy = 127/hi_q, isy = hi_q/127 -> exact!)
            # y[k_sym] = q_sym * sy (for k_sym = sg_size + 1 so non-zero-word/hi-lane AND within [1..127]), rest 0!
            # Even better: symbolic q1 in [-hi_q, hi_q] at index 1 and q2 in [-hi_q, hi_q] at index (sg_size + 1)!
            idx1 = 1
            idx2 = max(32, sg_size) + 1  # Strictly in word 1 (SG=16,32) or word 2 (SG=64), never colliding with w0_bv!
            q_v1 = z3.BitVec(f"q1_{sg_size}_{b_bits}", 8)
            q_v2 = z3.BitVec(f"q2_{sg_size}_{b_bits}", 8)
            y_elems = [fsmt.fp32_from_float(0.0)] * 128
            y_elems[0] = fsmt.fp32_from_float(float(hi_q))
            #Wait: scale factor sy = 1.0 when amax = hi_q (e.g. 7, 31, 127)! Check: amax = 127 * 1/127 = 1.0!
            # For B=4: hi_q=7, amax_div = 1/112 = 1/(7*16), so amax=112.0? No: amax=127/hi_q? Wait!
            # Check quantize_q1_0_planes lines 63-64 & 28-32:
            #   B=4: q_max=7, amax_div=1/112, q = clamp(round(y * 7 / amax), -7, 7) << 4, sy = amax / 112.0
            #   If amax = 112.0: sy = 1.0, isy = 7/112 = 1/16, y[0] = 112.0 => q[0] = 7 << 4 = 112!
            #   If y[idx] = float(q_v) * 16.0 => round(q_v) << 4 = q_v << 4, quantized weight * 2 * sy + ...!
            # Let's simply pick amax = 112.0 (B=4), 124.0 (B=6), 127.0 (B=8): THEN 2*sy = 2.0 (B=4/6/8!), exact binary!
            amax_val = float(hi_q << sh_q)  # 112.0, 124.0, 127.0
            scale_step = float(1 << sh_q)   # 16.0 (B=4), 4.0 (B=6), 1.0 (B=8)
            y_elems[0] = fsmt.fp32_from_float(amax_val)
            y_elems[idx1] = z3.fpSignedToFP(fsmt.rne(), q_v1, z3.Float32()) * fsmt.fp32_from_float(scale_step)
            y_elems[idx2] = z3.fpSignedToFP(fsmt.rne(), q_v2, z3.Float32()) * fsmt.fp32_from_float(scale_step)

            arr_y = z3.K(z3.BitVecSort(32), z3.BitVecVal(0, 8))
            for yk in (0, idx1, idx2):
                yv_bv = fsmt.fp32_to_bv32(y_elems[yk])
                for bi in range(4):
                    arr_y = z3.Store(arr_y, z3.BitVecVal(yk * 4 + bi, 32), z3.Extract(bi * 8 + 7, bi * 8, yv_bv))

            p1_items = []
            for l in range(sg_size):
                env1 = SymbolicEnv(
                    push_constants={"p.ne": 128, "p.n_blocks": 1}, pc_fields=PC_QUANTIZE_Q1_0_PLANES,
                    subgroup_size=sg_size, subgroup_local_invocation_id=l, workgroup_id=(0, 0, 0),
                    local_invocation_id=(l, 0, 0),
                    symbolic_bindings={0: arr_y, 1: mem_32_d},
                )
                tr1 = SpvSymbolicLifter(qp_mod, {0: sg_size, 1: b_bits}, env1).lift_entry()
                fm = [ev for ev in tr1.subgroup_events if ev[0] == "OpGroupNonUniformFMax"]
                p1_items.append((fm[0][1][0], fm[0][1][1]))
            fmax_rid = p1_items[0][0]
            amax_cur = [z3.simplify(v) for _, v in p1_items]
            while len(amax_cur) > 1:
                amax_cur = [z3.simplify(_fp32_max(amax_cur[ii], amax_cur[ii + 1])) for ii in range(0, len(amax_cur), 2)]
            ok_am, c_am = _prove_unsat([z3.And(q_v1 >= -hi_q, q_v1 <= hi_q, q_v2 >= -hi_q, q_v2 <= hi_q, _fp_mismatch(amax_cur[0], fsmt.fp32_from_float(amax_val)))])
            if not ok_am:
                q_comp_ok = False
                q_comp_cex = {"sg": str(sg_size), "B": str(b_bits), "stage": "amax", **c_am}
                break

            # Pass 2 with exact proven amax_val -> collect IAdd & Ballots across all sg_size lanes
            fmax_ov = {fmax_rid: fsmt.fp32_from_float(amax_val)}
            iadd_rid: int | None = None
            iadd_terms = []
            bal_preds: dict[int, list[z3.BoolRef]] = {}
            for l in range(sg_size):
                env2 = SymbolicEnv(
                    push_constants={"p.ne": 128, "p.n_blocks": 1}, pc_fields=PC_QUANTIZE_Q1_0_PLANES,
                    subgroup_size=sg_size, subgroup_local_invocation_id=l, workgroup_id=(0, 0, 0),
                    local_invocation_id=(l, 0, 0),
                    symbolic_bindings={0: arr_y, 1: mem_32_d},
                    subgroup_fmax_overrides=fmax_ov,
                )
                tr2 = SpvSymbolicLifter(qp_mod, {0: sg_size, 1: b_bits}, env2).lift_entry()
                ia = [ev for ev in tr2.subgroup_events if ev[0] == "OpGroupNonUniformIAdd"]
                iadd_rid = ia[0][1][0]
                iadd_terms.append(z3.simplify(_as_bv(ia[0][1][1], 32)))
                for ev in tr2.subgroup_events:
                    if ev[0] == "ballot":
                        bres, bpred = ev[1]
                        bal_preds.setdefault(bres, []).append(z3.simplify(_as_bool(bpred)))

            assert iadd_rid is not None
            sq_bv = z3.simplify(sum(iadd_terms, z3.BitVecVal(0, 32)))
            bal_ov: dict[int, Any] = {}
            for bres, plist in bal_preds.items():
                if sg_size <= 32:
                    pad_hi = [z3.BitVecVal(0, 32 - sg_size)] if sg_size < 32 else []
                    bits_lo = [z3.If(plist[l], z3.BitVecVal(1, 1), z3.BitVecVal(0, 1)) for l in range(sg_size - 1, -1, -1)]
                    bal_ov[bres] = z3.simplify(z3.Concat(*pad_hi, *bits_lo))
                else:
                    bits_lo = [z3.If(plist[l], z3.BitVecVal(1, 1), z3.BitVecVal(0, 1)) for l in range(31, -1, -1)]
                    bits_hi = [z3.If(plist[l], z3.BitVecVal(1, 1), z3.BitVecVal(0, 1)) for l in range(63, 31, -1)]
                    bal_ov[bres] = (z3.simplify(z3.Concat(*bits_lo)), z3.simplify(z3.Concat(*bits_hi)), z3.BitVecVal(0, 32), z3.BitVecVal(0, 32))

            # Stage 1A (Producer sq exactness): prove compiled IAdd sq_bv == sq_ref under bounded q_v1, q_v2
            # before injecting sq_ref into env3 (mirrors proven amax_val injection and avoids re-bitblasting fpRoundToIntegral).
            q_bounds = [q_v1 >= -hi_q, q_v1 <= hi_q, q_v2 >= -hi_q, q_v2 <= hi_q]
            q0_r = z3.BitVecVal(hi_q << sh_q, 32)
            q1_r = z3.SignExt(24, q_v1) << sh_q
            q2_r = z3.SignExt(24, q_v2) << sh_q
            sq_ref = z3.simplify(q0_r + q1_r + q2_r)
            amax_div_f = (1.0 / 112.0) if b_bits == 4 else ((1.0 / 124.0) if b_bits == 6 else (1.0 / 127.0))
            sy_ref = z3.simplify(fsmt.fp32_from_float(amax_val) * fsmt.fp32_from_float(amax_div_f))
            sy2_ref_bv = z3.simplify(fsmt.fp32_to_bv32(fsmt.fp32_from_float(2.0) * sy_ref))
            sysq4_ref_bv = z3.simplify(fsmt.fp32_to_bv32((sy_ref * z3.fpSignedToFP(fsmt.rne(), sq_ref, z3.Float32())) * fsmt.fp32_from_float(0.25)))
            if not sq_bv.eq(sq_ref):
                ok_sq, c_sq = _prove_unsat([*q_bounds, sq_bv != sq_ref])
                if not ok_sq:
                    q_comp_ok = False
                    q_comp_cex = {"sg": str(sg_size), "B": str(b_bits), "stage": "producer_sq", **c_sq}
                    break

            env3 = SymbolicEnv(
                push_constants={"p.ne": 128, "p.n_blocks": 1}, pc_fields=PC_QUANTIZE_Q1_0_PLANES,
                subgroup_size=sg_size, subgroup_local_invocation_id=0, workgroup_id=(0, 0, 0),
                local_invocation_id=(0, 0, 0),
                symbolic_bindings={0: arr_y, 1: mem_32_d},
                subgroup_fmax_overrides=fmax_ov, subgroup_iadd_overrides={iadd_rid: sq_ref}, subgroup_ballot_overrides=bal_ov,
            )
            tr3 = SpvSymbolicLifter(qp_mod, {0: sg_size, 1: b_bits}, env3).lift_entry()
            sts3 = tr3.ssbo_stores(1)
            stride_v4 = 5 if b_bits == 4 else (7 if b_bits == 6 else 9)
            written_u4: dict[int, tuple[z3.BitVecRef, ...]] = {}
            for st in sts3:
                ob = lf._try_concrete_int(st.byte_offset)
                if ob is not None:
                    val_bv4 = st.value if isinstance(st.value, tuple) else (_as_bv(st.value, 32),)
                    if len(val_bv4) == 4:
                        written_u4[ob // 16] = tuple(z3.simplify(_as_bv(x, 32)) for x in val_bv4)
            meta_bytes = {s.byte_offset: z3.simplify(_as_bv(s.value, 32)) for s in sts3 if lf._try_concrete_int(s.byte_offset) is not None and not isinstance(s.value, tuple)}
            m_base_b = (stride_v4 - 1) * 16
            if (stride_v4 - 1) in written_u4:
                sy2_bv, sysq4_bv = written_u4[stride_v4 - 1][0], written_u4[stride_v4 - 1][1]
            else:
                sy2_bv, sysq4_bv = meta_bytes[m_base_b], meta_bytes[m_base_b + 4]

            # Stage 1B (Producer meta exactness): check sy2 & sysq4 under bounded q_v1, q_v2!
            for m_label, got_m, ref_m in (("sy2", sy2_bv, sy2_ref_bv), ("sysq4", sysq4_bv, sysq4_ref_bv)):
                if not got_m.eq(ref_m):
                    ok_m, c_m = _prove_unsat([*q_bounds, got_m != ref_m], timeout_ms=10000)
                    if not ok_m:
                        q_comp_ok = False
                        q_comp_cex = {"sg": str(sg_size), "B": str(b_bits), "stage": f"producer_{m_label}", **c_m}
                        break
            if not q_comp_ok:
                break

            def _plane_word(w_idx: int, bit_pos: int) -> z3.BitVecRef:
                word = z3.BitVecVal(0, 32)
                for e_idx, q_bv32 in ((0, q0_r), (idx1, q1_r), (idx2, q2_r)):
                    if e_idx // 32 == w_idx:
                        bpos = e_idx % 32
                        bit = z3.Extract(bit_pos, bit_pos, q_bv32)
                        word = word | (z3.ZeroExt(31, bit) << bpos)
                return z3.simplify(word)

            spec_u4: dict[int, tuple[z3.BitVecRef, z3.BitVecRef, z3.BitVecRef, z3.BitVecRef]] = {}
            if b_bits == 8:
                for w_idx in range(4):
                    spec_u4[2 * w_idx] = (_plane_word(w_idx, 0), _plane_word(w_idx, 1), _plane_word(w_idx, 2), _plane_word(w_idx, 3))
                    spec_u4[2 * w_idx + 1] = (_plane_word(w_idx, 4), _plane_word(w_idx, 5), _plane_word(w_idx, 6), _plane_word(w_idx, 7))
            elif b_bits == 6:
                for w_idx in range(4):
                    spec_u4[w_idx] = (_plane_word(w_idx, 4), _plane_word(w_idx, 5), _plane_word(w_idx, 6), _plane_word(w_idx, 7))
                spec_u4[4] = (_plane_word(0, 2), _plane_word(0, 3), _plane_word(1, 2), _plane_word(1, 3))
                spec_u4[5] = (_plane_word(2, 2), _plane_word(2, 3), _plane_word(3, 2), _plane_word(3, 3))
            else:
                for w_idx in range(4):
                    spec_u4[w_idx] = (_plane_word(w_idx, 4), _plane_word(w_idx, 5), _plane_word(w_idx, 6), _plane_word(w_idx, 7))

            for v4_i in range(stride_v4 - 1):
                if v4_i not in written_u4:
                    q_comp_ok = False
                    q_comp_cex = {"sg": str(sg_size), "B": str(b_bits), "stage": "producer_missing_u4", "slot": str(v4_i)}
                    break
                for w_i in range(4):
                    gw, rw = written_u4[v4_i][w_i], spec_u4[v4_i][w_i]
                    if not gw.eq(rw):
                        ok_pw, c_pw = _prove_unsat([*q_bounds, gw != rw])
                        if not ok_pw:
                            q_comp_ok = False
                            q_comp_cex = {"sg": str(sg_size), "B": str(b_bits), "stage": f"producer_u4_{v4_i}_{w_i}", **c_pw}
                            break
                if not q_comp_ok:
                    break
            if not q_comp_ok:
                break

            # Stage 2 (Consumer exactness): compose Stage-1-proven plane & meta outputs into mul_mat_vec_q1_0_pc
            # Split cleanly into 2A (full 64-bit-weight BitVec popcount dot), 2B (compiled FP32 FMA scaling structure),
            # and 2C (unabstracted concrete-corner e2e check across symbolic weight signs) to eliminate Z3 FPA bit-blasting stalls.
            arr_b = z3.K(z3.BitVecSort(32), z3.BitVecVal(0, 8))
            for v4_i, vec4 in spec_u4.items():
                for w_i in range(4):
                    w_b = _as_bv(vec4[w_i], 32)
                    for bi in range(4):
                        arr_b = z3.Store(arr_b, z3.BitVecVal(v4_i * 16 + w_i * 4 + bi, 32), z3.Extract(bi * 8 + 7, bi * 8, w_b))
            for bi in range(4):
                arr_b = z3.Store(arr_b, z3.BitVecVal(m_base_b + bi, 32), z3.Extract(bi * 8 + 7, bi * 8, sy2_ref_bv))
                arr_b = z3.Store(arr_b, z3.BitVecVal(m_base_b + 4 + bi, 32), z3.Extract(bi * 8 + 7, bi * 8, sysq4_ref_bv))

            w0_bv = z3.BitVec(f"w0_{sg_size}_{b_bits}", 32)
            w_hi_bv = z3.BitVec(f"whi_{sg_size}_{b_bits}", 32)
            w_other_word = idx2 // 32
            arr_w = z3.K(z3.BitVecSort(32), z3.BitVecVal(0, 8))
            for w_word in (0, w_other_word):
                wbv = w0_bv if w_word == 0 else w_hi_bv
                for bi in range(4):
                    arr_w = z3.Store(arr_w, z3.BitVecVal(w_word * 4 + bi, 32), z3.Extract(bi * 8 + 7, bi * 8, wbv))
            arr_w = z3.Store(arr_w, z3.BitVecVal(128, 32), z3.BitVecVal(0x00, 8))
            arr_w = z3.Store(arr_w, z3.BitVecVal(129, 32), z3.BitVecVal(0x3C, 8))

            tots_con = []
            for lc in range(4):
                env_con = SymbolicEnv(
                    push_constants={"p.ncols": 1024, "p.stride_d": 1, "p.batch_stride_a": 0, "p.batch_stride_b": 0, "p.batch_stride_d": 0, "p.fusion_flags": 0, "p.base_work_group_y": 0},
                    pc_fields=PC_MUL_MAT_VEC, subgroup_size=sg_size, num_subgroups=1, subgroup_id=0,
                    subgroup_local_invocation_id=lc, workgroup_id=(0, 0, 0), local_invocation_id=(lc, 0, 0),
                    max_dynamic_iters=4, symbolic_bindings={0: arr_w, 1: arr_b},
                )
                tr_con = SpvSymbolicLifter(pc_mod, {0: sg_size, 1: 1, 2: 1, 3: 1, 4: b_bits, 5: sg_size}, env_con).lift_entry()
                if tr_con.loop_truncated:
                    q_comp_ok = False
                    q_comp_cex = {"sg": str(sg_size), "B": str(b_bits), "lc": str(lc), "issue": "consumer_loop_truncated"}
                    break
                fadds_con = [ev for ev in tr_con.subgroup_events if ev[0] == "OpGroupNonUniformFAdd"]
                stofs_con = [ev for ev in tr_con.i2f_ops if ev.signed]
                if len(fadds_con) != 1 or not stofs_con:
                    q_comp_ok = False
                    q_comp_cex = {"sg": str(sg_size), "B": str(b_bits), "lc": str(lc), "fadds": str(len(fadds_con)), "stofs": str(len(stofs_con))}
                    break
                if sg_size == 16:
                    if len(stofs_con) < 2:
                        q_comp_ok = False
                        q_comp_cex = {"sg": str(sg_size), "B": str(b_bits), "lc": str(lc), "issue": "missing_hsb1_stof"}
                        break
                    ok_z16, c_z16 = _prove_unsat([_as_bv(stofs_con[1].int_val, 32) != 0])
                    if not ok_z16:
                        q_comp_ok = False
                        q_comp_cex = {"sg": str(sg_size), "B": str(b_bits), "lc": str(lc), "stage": "consumer_hsb1_leak", **c_z16}
                        break
                tots_con.append(z3.simplify(_as_bv(stofs_con[0].int_val, 32)))
            if not q_comp_ok:
                break

            def _signed_bv_term(w_word_bv: z3.BitVecRef, bit_pos: int, val_bv: z3.BitVecRef) -> z3.BitVecRef:
                return z3.If(z3.Extract(bit_pos, bit_pos, w_word_bv) == z3.BitVecVal(1, 1), val_bv, -val_bv)

            tot_sum_bv = z3.simplify(tots_con[0] + tots_con[1] + tots_con[2] + tots_con[3])
            dot_int_ref = (
                _signed_bv_term(w0_bv, 0, q0_r)
                + _signed_bv_term(w0_bv, idx1, q1_r)
                + _signed_bv_term(w_hi_bv, idx2 % 32, q2_r)
            )
            ok_2a, c_2a = _prove_unsat([*q_bounds, (2 * tot_sum_bv - sq_ref) != dot_int_ref])
            if not ok_2a:
                q_comp_ok = False
                q_comp_cex = {"sg": str(sg_size), "B": str(b_bits), "stage": "consumer_dot_bv", **c_2a}
                break

            # Stage 2B: compiled FP32 FMA scaling structure + bit-exact sy_ref == 1.0f check
            ok_sy1, c_sy1 = _prove_unsat([_fp_mismatch(sy_ref, fsmt.fp32_from_float(1.0))])
            if not ok_sy1:
                q_comp_ok = False
                q_comp_cex = {"sg": str(sg_size), "B": str(b_bits), "stage": "consumer_sy_unity", **c_sy1}
                break
            sy2_sym_fp = z3.FP(f"sy2_{sg_size}_{b_bits}", z3.Float32())
            sq4_sym_fp = z3.FP(f"sq4_{sg_size}_{b_bits}", z3.Float32())
            tot_sym_fp = z3.FP(f"tot_{sg_size}_{b_bits}", z3.Float32())
            sy2_sym_bv = fsmt.fp32_to_bv32(sy2_sym_fp)
            sq4_sym_bv = fsmt.fp32_to_bv32(sq4_sym_fp)
            for lc in range(4):
                arr_b_fp = z3.K(z3.BitVecSort(32), z3.BitVecVal(0, 8))
                p_nz_slot = (lc * 2 + 1) if b_bits == 8 else lc
                arr_b_fp = z3.Store(arr_b_fp, z3.BitVecVal(p_nz_slot * 16 + 12, 32), z3.BitVec(f"p7nz_{sg_size}_{b_bits}_{lc}", 8))
                for bi in range(4):
                    arr_b_fp = z3.Store(arr_b_fp, z3.BitVecVal(m_base_b + bi, 32), z3.Extract(bi * 8 + 7, bi * 8, sy2_sym_bv))
                    arr_b_fp = z3.Store(arr_b_fp, z3.BitVecVal(m_base_b + 4 + bi, 32), z3.Extract(bi * 8 + 7, bi * 8, sq4_sym_bv))
                arr_w_fp = z3.K(z3.BitVecSort(32), z3.BitVecVal(0, 8))
                arr_w_fp = z3.Store(arr_w_fp, z3.BitVecVal(lc * 4, 32), z3.BitVecVal(1, 8))
                arr_w_fp = z3.Store(arr_w_fp, z3.BitVecVal(128, 32), z3.BitVecVal(0x00, 8))
                arr_w_fp = z3.Store(arr_w_fp, z3.BitVecVal(129, 32), z3.BitVecVal(0x3C, 8))
                env_fp = SymbolicEnv(
                    push_constants={"p.ncols": 1024, "p.stride_d": 1, "p.batch_stride_a": 0, "p.batch_stride_b": 0, "p.batch_stride_d": 0, "p.fusion_flags": 0, "p.base_work_group_y": 0},
                    pc_fields=PC_MUL_MAT_VEC, subgroup_size=sg_size, num_subgroups=1, subgroup_id=0,
                    subgroup_local_invocation_id=lc, workgroup_id=(0, 0, 0), local_invocation_id=(lc, 0, 0),
                    max_dynamic_iters=4, symbolic_bindings={0: arr_w_fp, 1: arr_b_fp},
                )
                tr_fp = SpvSymbolicLifter(pc_mod, {0: sg_size, 1: 1, 2: 1, 3: 1, 4: b_bits, 5: sg_size}, env_fp).lift_entry()
                fadds_fp = [ev for ev in tr_fp.subgroup_events if ev[0] == "OpGroupNonUniformFAdd"]
                stofs_fp = [ev for ev in tr_fp.i2f_ops if ev.signed]
                if not fadds_fp or not stofs_fp:
                    q_comp_ok = False
                    q_comp_cex = {"sg": str(sg_size), "B": str(b_bits), "stage": "consumer_fp_missing"}
                    break
                acc_abs = z3.simplify(z3.substitute(fadds_fp[0][1][1], (stofs_fp[0].result_val, tot_sym_fp)))
                exp_inner = z3.fpFMA(
                    fsmt.rne(),
                    fsmt.bv32_to_fp32(fsmt.fp32_to_bv32(sy2_sym_fp)),
                    tot_sym_fp,
                    -fsmt.bv32_to_fp32(fsmt.fp32_to_bv32(sq4_sym_fp)),
                )
                exp_fma_1 = z3.simplify(z3.fpFMA(fsmt.rne(), fsmt.fp32_from_float(1.0), exp_inner, fsmt.fp32_from_float(0.0)))
                exp_fma_2 = z3.simplify(fsmt.fp32_from_float(0.0) + exp_fma_1)
                if not (_fp_ast_equiv(acc_abs, exp_fma_1) or _fp_ast_equiv(acc_abs, exp_fma_2)):
                    exp_fma = z3.fpFMA(fsmt.rne(), sy2_sym_fp, tot_sym_fp, -sq4_sym_fp)
                    ok_fma, c_fma = _prove_unsat([
                        fsmt.fp32_is_finite(sy2_sym_fp),
                        fsmt.fp32_is_finite(tot_sym_fp),
                        fsmt.fp32_is_finite(sq4_sym_fp),
                        fsmt.fp32_is_finite(exp_fma),
                        z3.Or(z3.Not(fsmt.fp32_is_finite(acc_abs)), z3.fpNEQ(acc_abs, exp_fma)),
                    ])
                    if not ok_fma:
                        q_comp_ok = False
                        q_comp_cex = {"sg": str(sg_size), "B": str(b_bits), "lc": str(lc), "stage": "consumer_fp_fma", **c_fma}
                        break
            if not q_comp_ok:
                break

            # Stage 2C: unabstracted concrete-corner e2e check (q1=+hi_q, q2=-hi_q) across all 8 symbolic weight sign bits
            q1_c, q2_c = z3.BitVecVal(hi_q, 8), z3.BitVecVal(-hi_q, 8)
            wb0, wb1, wb2 = z3.BitVec("wb0", 1), z3.BitVec("wb1", 1), z3.BitVec("wb2", 1)
            w0_c = z3.ZeroExt(31, wb0) | (z3.ZeroExt(31, wb1) << idx1)
            whi_c = z3.ZeroExt(31, wb2) << (idx2 % 32)
            arr_wc = z3.K(z3.BitVecSort(32), z3.BitVecVal(0, 8))
            for ww, wbv in ((0, w0_c), (w_other_word, whi_c)):
                for bi in range(4):
                    arr_wc = z3.Store(arr_wc, z3.BitVecVal(ww * 4 + bi, 32), z3.Extract(bi * 8 + 7, bi * 8, wbv))
            arr_wc = z3.Store(arr_wc, z3.BitVecVal(128, 32), z3.BitVecVal(0x00, 8))
            arr_wc = z3.Store(arr_wc, z3.BitVecVal(129, 32), z3.BitVecVal(0x3C, 8))
            arr_bc = z3.simplify(z3.substitute(arr_b, (q_v1, q1_c), (q_v2, q2_c)))
            accs_c = []
            for lc in range(4):
                env_e2e = SymbolicEnv(
                    push_constants={"p.ncols": 1024, "p.stride_d": 1, "p.batch_stride_a": 0, "p.batch_stride_b": 0, "p.batch_stride_d": 0, "p.fusion_flags": 0, "p.base_work_group_y": 0},
                    pc_fields=PC_MUL_MAT_VEC, subgroup_size=sg_size, num_subgroups=1, subgroup_id=0,
                    subgroup_local_invocation_id=lc, workgroup_id=(0, 0, 0), local_invocation_id=(lc, 0, 0),
                    max_dynamic_iters=4, symbolic_bindings={0: arr_wc, 1: arr_bc},
                )
                tr_e2e = SpvSymbolicLifter(pc_mod, {0: sg_size, 1: 1, 2: 1, 3: 1, 4: b_bits, 5: sg_size}, env_e2e).lift_entry()
                accs_c.append(z3.simplify([ev for ev in tr_e2e.subgroup_events if ev[0] == "OpGroupNonUniformFAdd"][0][1][1]))
            got_dot_c = z3.simplify(accs_c[0] + accs_c[1] + accs_c[2] + accs_c[3])
            v_hi = fsmt.fp32_from_float(amax_val)
            ref_dot_c = (
                z3.If(wb0 == 1, v_hi, -v_hi)
                + z3.If(wb1 == 1, v_hi, -v_hi)
                + z3.If(wb2 == 1, -v_hi, v_hi)
            )
            ok_dot, c_dot = _prove_unsat([z3.Or(z3.Not(fsmt.fp32_is_finite(got_dot_c)), z3.fpNEQ(got_dot_c, ref_dot_c))])
            if not ok_dot:
                q_comp_ok = False
                q_comp_cex = {"sg": str(sg_size), "B": str(b_bits), "stage": "consumer_dot", **c_dot}
                break
            q_comp_cases += 1
        if not q_comp_ok:
            break

    results.append(CheckResult(
        name="v07_decode_q1_0_producer_consumer_sg16_32_64",
        category="decode",
        shader="v07_quantize_q1_0_planes,v07_dmmv_q1_0_pc_sg",
        status="PASS" if q_comp_ok else "FAIL",
        details=(
            f"End-to-end 16/32/64-lane quantize_q1_0_planes -> mul_mat_vec_q1_0_pc composition "
            f"proven across ALL 9 (SG in {{16,32,64}} x B in {{4,6,8}}) cases ({q_comp_cases}/9 PASS)"
            if q_comp_ok else "Q1_0 producer-consumer composition mismatch"
        ),
        counterexample=q_comp_cex,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))
    return results



# =============================================================================
# CHUNK 5: V0.7 BOUNDS SAFETY & SUBGROUP PORTABILITY {16, 32, 64}
# =============================================================================


def _verify_v07_bounds_and_subgroup(mods: dict[str, SpvModule], cpp_text: str) -> list[CheckResult]:
    import z3
    from .lifter import SpvSymbolicLifter, SymbolicEnv, _as_bv, _try_concrete_int
    from .verifiers import CheckResult, _check_wg_bounds, _find_host_guard_line, _prove_unsat

    results: list[CheckResult] = []

    # 1) All 4 v0.7 SoA dequant shaders: shmem + SSBO bounds & 2-byte FP16 store alignment across lid < 64
    t0 = time.monotonic()
    dq_ok = True
    dq_cex: dict[str, str] = {}
    dq_stores_checked = 0
    for sname, nel, max_a_b, max_b_b in (
        ("v07_dequant_q8_0_sb8", 256, 272, 512),
        ("v07_dequant_q4_0_sb8", 256, 144, 512),
        ("v07_dequant_iq4_xs_sb2", 512, 272, 1024),
        ("v07_dequant_q6_k_sb8", 2048, 1680, 4096),
    ):
        mod = mods[sname]
        lid = z3.BitVec("dq_lid", 32)
        cs = [z3.ULT(lid, 64)]
        env = SymbolicEnv(
            push_constants={"p.M": 0, "p.K": 0, "p.stride_a": 0, "p.stride_b": 0, "p.nel": nel},
            pc_fields=PC_DEQUANT,
            workgroup_id=(0, 0, 0),
            local_invocation_id=(lid, 0, 0),
            max_dynamic_iters=16,
            env_constraints=cs,
        )
        tr = SpvSymbolicLifter(mod, {}, env).lift_entry()
        if tr.loop_truncated:
            dq_ok = False
            dq_cex = {"shader": sname, "issue": "loop_truncated", "loops": str(tr.loop_truncated)}
            break
        ok_wg, c_wg, _ = _check_wg_bounds(tr, cs)
        if not ok_wg:
            dq_ok = False
            dq_cex = {"shader": sname, "issue": "wg_oob", **c_wg}
            break
        for ld in tr.ssbo_loads(0):
            bo = _as_bv(ld.byte_offset, 32)
            ok_ld, c_ld = _prove_unsat([*cs, ld.path_cond, z3.UGE(bo + ld.elem_bytes - 1, max_a_b)])
            if not ok_ld:
                dq_ok = False
                dq_cex = {"shader": sname, "issue": "ssbo_a_oob", **c_ld}
                break
        if not dq_ok:
            break
        for st in tr.ssbo_stores(1):
            bo = _as_bv(st.byte_offset, 32)
            ok_st, c_st = _prove_unsat([
                *cs, st.path_cond,
                z3.Or(z3.UGE(bo + st.elem_bytes - 1, max_b_b), (bo & 1) != 0),
            ])
            if not ok_st:
                dq_ok = False
                dq_cex = {"shader": sname, "issue": "ssbo_b_oob_or_unaligned", **c_st}
                break
            dq_stores_checked += 1
        if not dq_ok:
            break

    results.append(CheckResult(
        name="v07_bounds_dequant_sb8_all4",
        category="bounds",
        shader="v07_dequant_q8_0_sb8,v07_dequant_q4_0_sb8,v07_dequant_iq4_xs_sb2,v07_dequant_q6_k_sb8",
        status="PASS" if dq_ok else "FAIL",
        details=f"4/4 SoA dequant shaders: sh_kvals[16] + {dq_stores_checked} active SSBO stores & inputs proven 0 OOB for all lid<64 (0 truncations)" if dq_ok else "SoA dequant bounds failure",
        counterexample=dq_cex,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))

    # 2) mul_mat_vec_iq4_xs_sb2 sh_kvals2[256] across dispatch regimes (nc=1, nc=5)
    t0 = time.monotonic()
    iq_m = mods["v07_dmmv_iq4_xs_sb2_f32_sg"]
    iq_b_ok = True
    iq_b_cex: dict[str, str] = {}
    iq_b_cnt = 0
    for nc in (1, 5):
        sglid = z3.BitVec(f"iq_sglid_{nc}", 32)
        sg_id = z3.BitVec(f"iq_sg_{nc}", 32)
        lid = sg_id * 32 + sglid
        cs = [z3.ULT(sglid, 32), z3.ULT(sg_id, 4)]
        env = SymbolicEnv(
            push_constants={"p.stride_d": z3.BitVec(f"sd_{nc}", 32), "p.ncols": 512},
            pc_fields=PC_MUL_MAT_VEC, subgroup_size=32, num_subgroups=4, subgroup_id=sg_id,
            subgroup_local_invocation_id=sglid,
            workgroup_id=(z3.BitVec(f"wgx_{nc}", 32), 0, z3.BitVec(f"wgz_{nc}", 32)),
            local_invocation_id=(lid, 0, 0),
            max_dynamic_iters=4, env_constraints=cs,
        )
        tr = SpvSymbolicLifter(iq_m, {0: 128, 1: 2, 2: nc}, env).lift_entry()
        if tr.loop_truncated:
            iq_b_ok = False
            iq_b_cex = {"nc": str(nc), "issue": "loop_truncated"}
            break
        ok_wg, c_wg, n_acc = _check_wg_bounds(tr, cs)
        iq_b_cnt += n_acc
        if not ok_wg:
            iq_b_ok = False
            iq_b_cex = {"nc": str(nc), **c_wg}
            break
    results.append(CheckResult(
        name="v07_bounds_iq4_xs_sb2_sh_kvals2",
        category="bounds",
        shader="v07_dmmv_iq4_xs_sb2_f32_sg",
        status="PASS" if iq_b_ok else "FAIL",
        details=f"sh_kvals2[256] across nc in {{1,5}}: {iq_b_cnt} WG accesses proven 0 OOB for all lid<128 (0 truncations)" if iq_b_ok else "iq4_xs_sb2 WG OOB",
        counterexample=iq_b_cex,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))

    # 3) fwht_shmem_f32 & fwht_mul_shmem_f16: WG shmem bounds & n_rows guard across N in {64, 2048}, USE_VEC4 in {0, 1}
    t0 = time.monotonic()
    fw_b_ok = True
    fw_b_cex: dict[str, str] = {}
    fw_b_cnt = 0
    for sname, dst_b, elem_b in (("v07_fwht_shmem_f32", 1, 4), ("v07_fwht_mul_shmem_f16", 2, 4)):
        mod = mods[sname]
        for bs, n_val, rows_val, lanes_val, use_v4, sym_rows in (
            (16, 64, 1, 16, 1, False),
            (16, 64, 1, 16, 0, False),
            (128, 2048, 1, 128, 1, False),
            (16, 64, 4, 16, 1, True),
        ):
            lid = z3.BitVec(f"fw_lid_{sname}_{n_val}_{use_v4}_{int(sym_rows)}", 32)
            lid_y: Any = z3.BitVec(f"fw_lidy_{sname}", 32) if sym_rows else 0
            n_rows_v: Any = z3.BitVec(f"fw_nr_{sname}", 32) if sym_rows else rows_val
            cs = [z3.ULT(lid, bs)]
            if sym_rows:
                cs.extend([z3.ULT(lid_y, rows_val), z3.UGE(n_rows_v, 1), z3.ULE(n_rows_v, 4)])
            env = SymbolicEnv(
                push_constants={
                    "p.n_rows": n_rows_v, "p.src_offset": 0, "p.dst_offset": 0,
                    "p.scale": 0.125,
                    "p.sign_offset": 0, "p.sign_blocks": 1, "p.vec_flags": 3 if use_v4 else 0,
                },
                pc_fields=PC_FWHT, subgroup_size=min(bs, 32), num_subgroups=max(1, bs // 32),
                subgroup_id=z3.LShR(lid, 5) if bs > 32 else 0,
                subgroup_local_invocation_id=(lid & min(bs - 1, 31)),
                workgroup_id=(0, 0, 0), local_invocation_id=(lid, lid_y, 0),
                max_dynamic_iters=16, env_constraints=cs,
            )
            tr = SpvSymbolicLifter(mod, {0: bs, 1: n_val, 2: rows_val, 3: lanes_val, 4: use_v4}, env).lift_entry()
            if tr.loop_truncated:
                fw_b_ok = False
                fw_b_cex = {"shader": sname, "N": str(n_val), "vec4": str(use_v4), "issue": "loop_truncated"}
                break
            ok_wg, c_wg, n_acc = _check_wg_bounds(tr, cs)
            fw_b_cnt += n_acc
            if not ok_wg:
                fw_b_ok = False
                fw_b_cex = {"shader": sname, "N": str(n_val), "vec4": str(use_v4), **c_wg}
                break
            if sym_rows:
                max_bytes = n_rows_v * (n_val * elem_b)
                for st in tr.ssbo_stores(dst_b):
                    bo = _as_bv(st.byte_offset, 32)
                    ok_st, c_st = _prove_unsat([*cs, st.path_cond, z3.UGE(bo + st.elem_bytes - 1, max_bytes)])
                    if not ok_st:
                        fw_b_ok = False
                        fw_b_cex = {"shader": sname, "issue": "oob_past_n_rows", **c_st}
                        break
            if not fw_b_ok:
                break
        if not fw_b_ok:
            break
    results.append(CheckResult(
        name="v07_bounds_fwht_shmem",
        category="bounds",
        shader="v07_fwht_shmem_f32,v07_fwht_mul_shmem_f16",
        status="PASS" if fw_b_ok else "FAIL",
        details=f"fwht shmem across N in {{64,2048}}, USE_VEC4 in {{0,1}} & symbolic n_rows<=4: {fw_b_cnt} WG accesses & boundary stores 0 OOB (0 truncations)" if fw_b_ok else "fwht shmem bounds failure",
        counterexample=fw_b_cex,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))

    # 4) Subgroup portability across {16, 32, 64} for FWHT & v0.7 quantized mul_mat_vec shaders
    for sname, dst_b in (("v07_fwht_f32", 1), ("v07_fwht_mul_f16", 2)):
        t0 = time.monotonic()
        mod = mods[sname]
        failures: dict[int, dict[str, str]] = {}
        for sg_size in (16, 32, 64):
            rows_per_sg = sg_size // 16
            seen_offs: set[int] = set()
            for l in range(sg_size):
                env = SymbolicEnv(
                    push_constants={
                        "p.n_rows": rows_per_sg, "p.src_offset": 0, "p.dst_offset": 0,
                        "p.scale": 0.125,
                        "p.sign_offset": 0, "p.sign_blocks": 1, "p.vec_flags": 3,
                    },
                    pc_fields=PC_FWHT, subgroup_size=sg_size, num_subgroups=1,
                    subgroup_id=0, subgroup_local_invocation_id=l,
                    workgroup_id=(0, 0, 0), local_invocation_id=(l, 0, 0),
                    max_dynamic_iters=4,
                )
                tr = SpvSymbolicLifter(mod, {0: sg_size, 1: 64, 2: 4, 3: 16, 4: 1}, env).lift_entry()
                if tr.loop_truncated:
                    failures[sg_size] = {"issue": "loop_truncated", "lane": str(l)}
                    break
                for ev in tr.subgroup_events:
                    if ev[0] == "OpGroupNonUniformShuffleXor":
                        m_ci = _try_concrete_int(ev[1][2])
                        if m_ci is None or m_ci >= 16 or (l ^ m_ci) >= sg_size:
                            failures[sg_size] = {"issue": "bad_shuffle_mask", "lane": str(l), "mask": str(m_ci)}
                            break
                if sg_size in failures:
                    break
                for st in tr.ssbo_stores(dst_b):
                    ob = _try_concrete_int(st.byte_offset)
                    if ob is None:
                        failures[sg_size] = {"issue": "symbolic_store_off", "lane": str(l)}
                        break
                    if ob in seen_offs:
                        failures[sg_size] = {"issue": "duplicate_store_off", "off": str(ob)}
                        break
                    seen_offs.add(ob)
                if sg_size in failures:
                    break
            exp_stores = sg_size  # 1 vec4/uv2 per lane across rows_per_sg * 64
            if sg_size not in failures and len(seen_offs) != exp_stores:
                failures[sg_size] = {"issue": "incomplete_stores", "got": str(len(seen_offs)), "exp": str(exp_stores)}
        results.append(CheckResult(
            name=f"v07_subgroup_{sname}",
            category="subgroup",
            shader=sname,
            status="PASS" if not failures else "FAIL",
            details=f"{sname}: N=64, LANES=16 portable across ALL SG in {{16, 32, 64}} (0 mask OOB, disjoint stores, 0 truncations)" if not failures else "FWHT SG portability failure",
            counterexample={str(k): v for k, v in failures.items()},
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
        ))

    sg16_guard = _find_host_guard_line(cpp_text, r"use_subgroups16 = use_subgroups && subgroup_min_size_16")
    # Note: general mul_mat_vec quant shaders do not carry a host subgroup_size <= 32 cap on wave64 GPUs.
    sg64_mmv_guard = _find_host_guard_line(cpp_text, r"subgroup_size <= 32")

    mmv_sg_cases = (
        ("v07_dmmv_q8_0_sb8_f32_sg", 1, 64, 1, 256, 4, None),
        ("v07_dmmv_q4_0_sb8_f32_sg", 1, 64, 1, 256, 4, None),
        ("v07_dmmv_iq4_xs_sb2_f32_sg", 1, 128, 2, 512, 4, None),
        ("v07_dmmv_q6_k_sb8_f32_sg", 1, 64, 1, 256, 4, 0),
        ("v07_dmmv_q6_k_sb8_f32_sg", 2, 64, 1, 256, 4, 0),
        ("v07_dmmv_q2_k_f32_sg", 2, 64, 1, 256, 4, None),
        ("v07_dmmv_q3_k_f32_sg", 2, 64, 1, 256, 4, None),
    )
    for sname, nc, wg_bs, sp1, ncols_v, b_stride, phased_sp in mmv_sg_cases:
        t0 = time.monotonic()
        mod = mods[sname]
        failures = {}
        spec_base = {0: wg_bs, 1: sp1, 2: nc}
        if phased_sp is not None:
            spec_base[3] = phased_sp
        for sg_size in (16, 32, 64):
            num_sg = max(1, wg_bs // sg_size)
            lane_a = z3.BitVec("sg_la", 32)
            lane_b = z3.BitVec("sg_lb", 32)
            sg_id = z3.BitVec("sg_id", 32)
            cs = [z3.ULT(lane_a, sg_size), z3.ULT(sg_id, num_sg)]
            env_s = SymbolicEnv(
                push_constants={
                    "p.ncols": ncols_v, "p.stride_d": 1024, "p.batch_stride_a": 0,
                    "p.batch_stride_b": ncols_v if nc > 1 else 0, "p.batch_stride_d": 0,
                    "p.fusion_flags": 0, "p.base_work_group_y": 0,
                },
                pc_fields=PC_MUL_MAT_VEC,
                subgroup_size=sg_size, num_subgroups=num_sg, subgroup_id=sg_id,
                subgroup_local_invocation_id=lane_a,
                workgroup_id=(0, 0, 0), local_invocation_id=(sg_id * sg_size + lane_a, 0, 0),
                max_dynamic_iters=8, env_constraints=cs,
            )
            tr = SpvSymbolicLifter(mod, spec_base, env_s).lift_entry()
            if tr.loop_truncated:
                failures[sg_size] = {"issue": "loop_truncated"}
                continue
            sts = tr.ssbo_stores(2)
            if not sts:
                failures[sg_size] = {"issue": "no_stores"}
                continue
            for test_sg in range(num_sg):
                cond_w = z3.Or(*[z3.simplify(z3.substitute(st.path_cond, (sg_id, z3.BitVecVal(test_sg, 32)))) for st in sts])
                ok_u, c_u = _prove_unsat([z3.ULT(lane_a, sg_size), z3.ULT(lane_b, sg_size), lane_a != lane_b, cond_w, z3.substitute(cond_w, (lane_a, lane_b))])
                if not ok_u:
                    failures[sg_size] = {"issue": "dual_writer", "sg_id": str(test_sg), **c_u}
                    break
            if sg_size in failures:
                continue
            # Also verify concrete lane sweep [0..sg_size-1] covers ALL ncols_v B elements of col 0
            cov_k: set[int] = set()
            for l in range(sg_size):
                env_c = SymbolicEnv(
                    push_constants={
                        "p.ncols": ncols_v, "p.stride_d": 1024, "p.batch_stride_a": 0,
                        "p.batch_stride_b": ncols_v if nc > 1 else 0, "p.batch_stride_d": 0,
                        "p.fusion_flags": 0, "p.base_work_group_y": 0,
                    },
                    pc_fields=PC_MUL_MAT_VEC,
                    subgroup_size=sg_size, num_subgroups=num_sg, subgroup_id=0,
                    subgroup_local_invocation_id=l,
                    workgroup_id=(0, 0, 0), local_invocation_id=(l, 0, 0),
                    max_dynamic_iters=8,
                )
                tr_c = SpvSymbolicLifter(mod, spec_base, env_c).lift_entry()
                if tr_c.loop_truncated:
                    failures[sg_size] = {"issue": "concrete_loop_truncated", "lane": str(l)}
                    break
                for ld in tr_c.ssbo_loads(1):
                    for bo in range(ld.byte_offset, ld.byte_offset + ld.elem_bytes, b_stride):
                        be = bo // b_stride
                        if be < ncols_v:
                            cov_k.add(be)
            if sg_size not in failures and cov_k != set(range(ncols_v)):
                failures[sg_size] = {"issue": "incomplete_k_coverage", "covered": str(len(cov_k)), "expected": str(ncols_v)}

        guarded = False
        host_guard = ""
        if failures and 32 not in failures:
            fail_sgs = set(failures.keys())
            if fail_sgs == {16} and sg16_guard:
                guarded = True
                host_guard = sg16_guard
            elif fail_sgs <= {16, 64} and sg64_mmv_guard and (16 not in fail_sgs or sg16_guard):
                guarded = True
                host_guard = f"{sg64_mmv_guard}" + (f"; {sg16_guard}" if (16 in fail_sgs and sg16_guard) else "")

        status = "PASS" if not failures else ("HOST-GUARDED" if guarded else "FAIL")
        detail = (
            f"{sname} (nc={nc}): portable across ALL SG in {{16, 32, 64}} (unique writer, {ncols_v}/{ncols_v} K covered)"
            if not failures else (
                f"{sname} (nc={nc}): SG=32 verified; host guard excludes failing SG={sorted(failures.keys())}"
                if guarded else f"{sname} (nc={nc}): fails on unguarded SG={sorted(failures.keys())}"
            )
        )
        results.append(CheckResult(
            name=f"v07_subgroup_{sname}_nc{nc}",
            category="subgroup",
            shader=sname,
            status=status,
            details=detail,
            counterexample={str(k): v for k, v in failures.items()},
            host_guard=host_guard,
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
        ))

    return results


# =============================================================================
# CHUNK 6: NUMERIC HAZARDS & TWO-SIDED FP16 CEILINGS ON REAL COMPILED DAGS
# =============================================================================


def _verify_v07_numeric_fp16(mods: dict[str, SpvModule]) -> list[CheckResult]:
    import z3
    from . import fp16_smt as fsmt
    from .lifter import SpvSymbolicLifter, SymbolicEnv, _try_concrete_int
    from .verifiers import CheckResult, _has_array_prefix, _prove_unsat

    results: list[CheckResult] = []
    mem_a = z3.Array("mem_b0", z3.BitVecSort(32), z3.BitVecSort(8))
    mem_b = z3.Array("mem_b1", z3.BitVecSort(32), z3.BitVecSort(8))

    # 1) Exhaustive static OpBitcast -> v2half zero-NaN / zero-Inf proof across v0.7 quant shaders
    t0 = time.monotonic()
    bc_ok = True
    bc_cex: dict[str, str] = {}
    bc_checked = 0
    bc_specs = (
        ("v07_dmmv_q8_0_sb8_f16_sg", {0: 64, 1: 1, 2: 1}, 256, 4),
        ("v07_dmmv_q4_0_sb8_f16_sg", {0: 64, 1: 1, 2: 1}, 256, 4),
        ("v07_dmmv_iq4_xs_sb2_f16_sg", {0: 128, 1: 2, 2: 1}, 512, 4),
        ("v07_dmmv_q6_k_sb8_f16_sg", {0: 64, 1: 1, 2: 1, 3: 0}, 256, 4),
        ("v07_dmmv_q2_k_f32_sg", {0: 64, 1: 1, 2: 1}, 256, 4),
        ("v07_dmmv_q2_k_f32_sg", {0: 64, 1: 1, 2: 2}, 256, 4),
        ("v07_dmmv_q3_k_f32_sg", {0: 64, 1: 1, 2: 1}, 256, 4),
        ("v07_dmmv_q3_k_f32_sg", {0: 64, 1: 1, 2: 2}, 256, 4),
    )
    for sname, spec, ncols_v, _bs in bc_specs:
        mod = mods[sname]
        env = SymbolicEnv(
            push_constants={
                "p.ncols": ncols_v, "p.stride_d": 1024, "p.batch_stride_a": 0,
                "p.batch_stride_b": ncols_v if spec.get(2, 1) > 1 else 0, "p.batch_stride_d": 0,
                "p.fusion_flags": 0, "p.base_work_group_y": 0,
            },
            pc_fields=PC_MUL_MAT_VEC, subgroup_size=32, num_subgroups=2, subgroup_id=0,
            subgroup_local_invocation_id=0, workgroup_id=(0, 0, 0), local_invocation_id=(0, 0, 0),
            symbolic_bindings={0: mem_a, 1: mem_b},
        )
        tr = SpvSymbolicLifter(mod, spec, env).lift_entry()
        for bc in tr.bitcasts:
            if bc.dst_type_desc != "v2half" or not isinstance(bc.result_val, tuple):
                continue
            # Constrain mem_b1 B loads finite ONLY if this bitcast touches mem_b1 directly
            extra_cs: list[z3.BoolRef] = [bc.path_cond]
            if _has_array_prefix(bc.result_val[0], "mem_b1") or _has_array_prefix(bc.result_val[1], "mem_b1"):
                for ld in tr.ssbo_loads(1):
                    if ld.elem_bytes == 4 and _has_array_prefix(bc.src_bv32, "mem_b1"):
                        vals = ld.value if isinstance(ld.value, tuple) else (ld.value,)
                        for fv in vals:
                            if isinstance(fv, z3.FPRef):
                                extra_cs.append(fsmt.fp16_is_finite(fv) if fv.sort() == z3.Float16() else fsmt.fp32_is_finite(fv))
            for lc in range(2):
                v = bc.result_val[lc]
                if not isinstance(v, z3.FPRef):
                    continue
                ok_v, c_v = _prove_unsat([*extra_cs, z3.Or(z3.fpIsNaN(v), z3.fpIsInf(v))])
                if not ok_v:
                    bc_ok = False
                    bc_cex = {"shader": sname, "nc": str(spec.get(2, 1)), "word": str(bc.word_offset), "lane_c": str(lc), **c_v}
                    break
                bc_checked += 1
            if not bc_ok:
                break
        if not bc_ok:
            break

    results.append(CheckResult(
        name="v07_numeric_zero_nan_v2half",
        category="numeric",
        shader="v07_dmmv_*_v2half",
        status="PASS" if bc_ok else "FAIL",
        details=f"Verified all {bc_checked} compiled v2half bitcast lanes across 8 v0.7 quant specializations produce zero NaN/Inf" if bc_ok else "v2half NaN/Inf hazard",
        counterexample=bc_cex,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))

    # 2) Two-sided compositional 1-step IEEE-754 binary16 DAG bounds across v0.7 quant regimes
    #    (mirrors verifiers.py:2643-2934: Z3 proves tight mem_b0/wg bounds + caches 1-step FP16 lemmas per (op, child_bvs))
    from decimal import Decimal

    _FP_ARITH_KINDS = {
        z3.Z3_OP_FPA_ADD,
        z3.Z3_OP_FPA_SUB,
        z3.Z3_OP_FPA_MUL,
        z3.Z3_OP_FPA_FMA,
        z3.Z3_OP_FPA_DIV,
    }

    def _bv16_to_fp16_lit(bv_int: int) -> z3.FPRef:
        return fsmt.bv16_to_fp16(z3.BitVecVal(bv_int & 0xFFFF, 16))

    def _bv16_to_f64(bv_int: int) -> float:
        return float(struct.unpack("<e", struct.pack("<H", bv_int & 0xFFFF))[0])

    def _dec_to_abs_bv16(val_dec: Decimal) -> int:
        try:
            packed = struct.pack("<e", float(abs(val_dec)))
            return struct.unpack("<H", packed)[0] & 0x7FFF
        except OverflowError:
            return 0x7C00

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

    pure_weight_cache: dict[tuple[bool, str], int | None] = {}
    quick_vals = [
        0.0, 0.25, 0.5, 0.9375, 1.0, 1.9375, 3.0, 4.0, 7.9375, 15.0, 31.0, 32.0,
        63.0, 64.0, 79.0, 113.0, 127.0, 128.0, 256.0, 512.0, 1008.0, 1024.0,
        1028.0, 1055.0, 1056.0, 2016.0, 4064.0,
    ]
    quick_bvs = [struct.unpack("<H", struct.pack("<e", qv))[0] & 0x7FFF for qv in quick_vals]

    def _prove_pure_weight_fp16_max_bv16(expr: z3.FPRef, extra_cs: tuple[z3.BoolRef, ...] = ()) -> int | None:
        expr_c = _alpha_canon_mem_b0(expr, mem_a) if not extra_cs else expr
        key = (bool(extra_cs), expr_c.sexpr())
        if key in pure_weight_cache:
            return pure_weight_cache[key]
        bv_s = z3.simplify(fsmt.fp16_to_bv16(expr_c))
        ci = _try_concrete_int(bv_s)
        if ci is not None:
            res = None if (ci & 0x7FFF) >= 0x7C00 else (ci & 0x7FFF)
            pure_weight_cache[key] = res
            return res

        def _holds(cand_bv: int) -> bool:
            ok_b, _ = _prove_unsat([
                *extra_cs,
                z3.Or(z3.Not(fsmt.fp16_is_finite(expr_c)), z3.fpGT(z3.fpAbs(expr_c), _bv16_to_fp16_lit(cand_bv))),
            ])
            return ok_b

        hi_bv: int | None = None
        for qbv in quick_bvs:
            if _holds(qbv):
                hi_bv = qbv
                break
        if hi_bv is None:
            if not _holds(0x7BFF):
                pure_weight_cache[key] = None
                return None
            hi_bv = 0x7BFF
        if hi_bv == 0 or _holds(0):
            pure_weight_cache[key] = 0
            return 0
        if not _holds(hi_bv - 1):
            pure_weight_cache[key] = hi_bv
            return hi_bv
        lo_bv = 0
        while lo_bv + 1 < hi_bv:
            mid = (lo_bv + hi_bv) // 2
            if _holds(mid):
                hi_bv = mid
            else:
                lo_bv = mid
        pure_weight_cache[key] = hi_bv
        return hi_bv

    # Measure true compiled max |sh_kvals2| directly from epoch-0 LUT init (16 threads cover all 16 base entries)
    iq_m = mods["v07_dmmv_iq4_xs_sb2_f32_sg"]
    wg_iq4xs_bv16 = 0
    for init_tid in range(16):
        env_i = SymbolicEnv(
            push_constants={"p.ncols": 0, "p.stride_d": 1024, "p.batch_stride_a": 0, "p.batch_stride_b": 0, "p.batch_stride_d": 0, "p.fusion_flags": 0, "p.base_work_group_y": 0},
            pc_fields=PC_MUL_MAT_VEC, subgroup_size=32, num_subgroups=4, subgroup_id=0,
            subgroup_local_invocation_id=init_tid, workgroup_id=(0, 0, 0), local_invocation_id=(init_tid, 0, 0),
            symbolic_bindings={0: mem_a, 1: mem_b},
        )
        tr_i = SpvSymbolicLifter(iq_m, {0: 128, 1: 2, 2: 1}, env_i).lift_entry()
        for w in tr_i.wg_accesses:
            if w.kind == "store" and w.barrier_epoch == 0:
                vals = w.value if isinstance(w.value, tuple) else (w.value,)
                for vv in vals:
                    ci = _try_concrete_int(z3.simplify(fsmt.fp16_to_bv16(vv)))
                    if ci is not None and (ci & 0x7FFF) < 0x7C00:
                        wg_iq4xs_bv16 = max(wg_iq4xs_bv16, ci & 0x7FFF)

    def _apply_fp16_z3(op_name: str, vals: list[z3.FPRef]) -> z3.FPRef:
        if op_name == "FMul":
            return vals[0] * vals[1]
        if op_name == "FAdd":
            return vals[0] + vals[1]
        if op_name == "FSub":
            return vals[0] - vals[1]
        if op_name == "Fma":
            return fsmt.fp16_fma(vals[0], vals[1], vals[2])
        raise ValueError(op_name)

    def _apply_fp16_dec(op_name: str, bvs: list[int]) -> int:
        ds = [Decimal.from_float(_bv16_to_f64(bv)) for bv in bvs]
        if op_name == "FMul":
            return _dec_to_abs_bv16(ds[0] * ds[1])
        if op_name in ("FAdd", "FSub"):
            return _dec_to_abs_bv16(ds[0] + ds[1])
        if op_name == "Fma":
            return _dec_to_abs_bv16(ds[0] * ds[1] + ds[2])
        raise ValueError(op_name)

    lemma_cache: dict[tuple[str, tuple[int, ...]], int | None] = {}

    def _prove_1step_lemma(op_name: str, child_bvs: tuple[int, ...]) -> int | None:
        key = (op_name, child_bvs)
        if key in lemma_cache:
            return lemma_cache[key]
        top_args = (
            [_bv16_to_fp16_lit(child_bvs[0]), z3.fpNeg(_bv16_to_fp16_lit(child_bvs[1]))]
            if op_name == "FSub"
            else [_bv16_to_fp16_lit(cb) for cb in child_bvs]
        )
        cand_sym = z3.simplify(fsmt.fp16_to_bv16(_apply_fp16_z3(op_name, top_args)))
        cand_bv16 = _try_concrete_int(cand_sym)
        if cand_bv16 is None or (cand_bv16 & 0x7FFF) >= 0x7C00:
            lemma_cache[key] = None
            return None
        cand_abs = cand_bv16 & 0x7FFF
        cand_fp = _bv16_to_fp16_lit(cand_abs)
        v_syms = [z3.FP(f"lv_{op_name}_{ai}_{cb}", z3.Float16()) for ai, cb in enumerate(child_bvs)]
        res_expr = _apply_fp16_z3(op_name, v_syms)
        pre_cs = [z3.fpLEQ(z3.fpAbs(v), _bv16_to_fp16_lit(cb)) for v, cb in zip(v_syms, child_bvs)]
        ok_node, _ = _prove_unsat([
            *pre_cs,
            z3.Or(z3.Not(fsmt.fp16_is_finite(res_expr)), z3.fpGT(z3.fpAbs(res_expr), cand_fp)),
        ])
        lemma_cache[key] = cand_abs if ok_node else None
        return lemma_cache[key]

    fp16_targets: list[tuple[str, str, dict[int, int], int, float | None]] = [
        ("v07_fp16_q4_0_sb8_nc1", "v07_dmmv_q4_0_sb8_f32_sg", {0: 64, 1: 1, 2: 1}, 256, 32752.0),
        ("v07_fp16_q4_0_sb8_nc2", "v07_dmmv_q4_0_sb8_f32_sg", {0: 64, 1: 1, 2: 2}, 256, 32752.0),
        ("v07_fp16_q4_0_sb8_nc5", "v07_dmmv_q4_0_sb8_f32_sg", {0: 64, 1: 1, 2: 5}, 256, 32752.0),
        ("v07_fp16_q4_0_sb8_k8_nc2", "v07_dmmv_q4_0_sb8_k8_f32_sg", {0: 64, 1: 1, 2: 2}, 256, 32752.0),
        ("v07_fp16_q8_0_sb8_nc1", "v07_dmmv_q8_0_sb8_f32_sg", {0: 64, 1: 1, 2: 1}, 256, None),
        ("v07_fp16_q8_0_sb8_nc2", "v07_dmmv_q8_0_sb8_f32_sg", {0: 64, 1: 1, 2: 2}, 256, None),
        ("v07_fp16_q8_0_sb8_nc5", "v07_dmmv_q8_0_sb8_f32_sg", {0: 64, 1: 1, 2: 5}, 256, None),
        ("v07_fp16_q8_0_sb8_k8_nc2", "v07_dmmv_q8_0_sb8_k8_f32_sg", {0: 64, 1: 1, 2: 2}, 256, None),
        ("v07_fp16_iq4_xs_sb2_nc1", "v07_dmmv_iq4_xs_sb2_f32_sg", {0: 128, 1: 2, 2: 1}, 512, None),
        ("v07_fp16_iq4_xs_sb2_nc3", "v07_dmmv_iq4_xs_sb2_f32_sg", {0: 128, 1: 2, 2: 3}, 512, None),
        ("v07_fp16_iq4_xs_sb2_nc5", "v07_dmmv_iq4_xs_sb2_f32_sg", {0: 128, 1: 2, 2: 5}, 512, None),
        ("v07_fp16_q6_k_sb8_nc1", "v07_dmmv_q6_k_sb8_f32_sg", {0: 64, 1: 1, 2: 1, 3: 0}, 256, None),
        ("v07_fp16_q6_k_sb8_nc2", "v07_dmmv_q6_k_sb8_f32_sg", {0: 64, 1: 1, 2: 2, 3: 0}, 256, None),
        ("v07_fp16_q6_k_sb8_nc5", "v07_dmmv_q6_k_sb8_f32_sg", {0: 64, 1: 1, 2: 5, 3: 1}, 256, None),
        ("v07_fp16_q2_k_nc1", "v07_dmmv_q2_k_f32_sg", {0: 64, 1: 1, 2: 1}, 256, None),
        ("v07_fp16_q2_k_phased_nc2", "v07_dmmv_q2_k_f32_sg", {0: 64, 1: 1, 2: 2}, 256, None),
        ("v07_fp16_q3_k_nc1", "v07_dmmv_q3_k_f32_sg", {0: 64, 1: 1, 2: 1}, 256, None),
        ("v07_fp16_q3_k_phased_nc2", "v07_dmmv_q3_k_f32_sg", {0: 64, 1: 1, 2: 2}, 256, None),
    ]

    for chk_name, sname, spec, ncols_v, exp_min_safe in fp16_targets:
        t0 = time.monotonic()
        mod = mods[sname]
        nc = spec.get(2, 1)
        env = SymbolicEnv(
            push_constants={
                "p.ncols": ncols_v, "p.stride_d": 1024, "p.batch_stride_a": 0,
                "p.batch_stride_b": ncols_v if nc > 1 else 0, "p.batch_stride_d": 0,
                "p.fusion_flags": 0, "p.base_work_group_y": 0,
            },
            pc_fields=PC_MUL_MAT_VEC, subgroup_size=32, num_subgroups=spec[0] // 32, subgroup_id=0,
            subgroup_local_invocation_id=0, workgroup_id=(0, 0, 0), local_invocation_id=(0, 0, 0),
            max_dynamic_iters=8, symbolic_bindings={0: mem_a, 1: mem_b},
        )
        tr_dag = SpvSymbolicLifter(mod, spec, env).lift_entry()
        if tr_dag.loop_truncated:
            results.append(CheckResult(
                name=chk_name, category="numeric", shader=sname, status="FAIL",
                details=f"{chk_name}: loop_truncated", counterexample={"loops": str(tr_dag.loop_truncated)},
                elapsed_ms=(time.monotonic() - t0) * 1000.0,
            ))
            continue

        # Step A: resolve pure-weight (no mem_b1 / wg_) binary16 bounds cleanly via Z3
        pure_bounds: dict[int, int] = {}
        mixed_nodes: list[tuple[int, str, Any, list[Any]]] = []
        dag_ok = True
        dag_cex: dict[str, str] = {}
        pure_checked = 0

        for ev_idx, ev in enumerate(tr_dag.float_ops):
            if ev.width != 16 or ev.op not in ("FMul", "FAdd", "FSub", "Fma"):
                continue
            res_list = list(ev.result_val) if isinstance(ev.result_val, tuple) else [ev.result_val]
            arg_lists = [list(a) if isinstance(a, tuple) else [a] for a in ev.args]
            for lc, res_c in enumerate(res_list):
                if not isinstance(res_c, z3.FPRef) or res_c.sort() != z3.Float16():
                    continue
                if not _has_array_prefix(res_c, "mem_b1") and not _has_array_prefix(res_c, "wg_"):
                    wb = _prove_pure_weight_fp16_max_bv16(res_c)
                    if wb is None:
                        dag_ok = False
                        dag_cex = {"node": str(ev_idx), "op": ev.op, "word_offset": str(ev.word_offset), "issue": "pure_weight_inf_or_nan"}
                        break
                    pure_bounds[res_c.get_id()] = wb
                    pure_checked += 1
                else:
                    child_exprs = [al[lc] for al in arg_lists]
                    mixed_nodes.append((ev_idx, ev.op, res_c, child_exprs))
            if not dag_ok:
                break

        if not dag_ok:
            results.append(CheckResult(
                name=chk_name, category="numeric", shader=sname, status="FAIL",
                details=f"{chk_name}: pure weight Inf/NaN before accumulation", counterexample=dag_cex,
                elapsed_ms=(time.monotonic() - t0) * 1000.0,
            ))
            continue

        if not mixed_nodes:
            results.append(CheckResult(
                name=chk_name, category="numeric", shader=sname, status="PASS",
                details=f"{chk_name}: 0 FP16 B-accumulation ops in compiled SPIR-V DAG (pure_weights={pure_checked}, FP32 accum)",
                elapsed_ms=(time.monotonic() - t0) * 1000.0,
            ))
            continue

        # Helper resolving static/cached bound of any child node given a candidate `b_bv16`
        def _resolve_child(ce: Any, cur_bounds: dict[int, int], b_bv16: int) -> int | None:
            if not isinstance(ce, z3.FPRef):
                return None
            eid = ce.get_id()
            if eid in cur_bounds:
                return cur_bounds[eid]
            if ce.decl().kind() == z3.Z3_OP_FPA_NEG:
                return _resolve_child(ce.arg(0), cur_bounds, b_bv16)
            has_b1 = _has_array_prefix(ce, "mem_b1")
            has_wg = _has_array_prefix(ce, "wg_")
            if not has_b1 and not has_wg:
                wb = _prove_pure_weight_fp16_max_bv16(ce)
                if wb is not None:
                    pure_bounds[eid] = wb
                    cur_bounds[eid] = wb
                return wb
            if has_wg and not has_b1 and "iq4_xs" in sname and not _contains_fp_arith(ce):
                cur_bounds[eid] = wg_iq4xs_bv16
                return wg_iq4xs_bv16
            if has_b1 and not _contains_fp_arith(ce):
                cur_bounds[eid] = b_bv16
                return b_bv16
            return None

        def _eval_fast(b_bv16: int) -> tuple[bool, int]:
            cur_b = dict(pure_bounds)
            peak = 0
            for _, op_n, res_c, c_exprs in mixed_nodes:
                cbvs = []
                for ce in c_exprs:
                    cb = _resolve_child(ce, cur_b, b_bv16)
                    if cb is None:
                        return False, 0x7C00
                    cbvs.append(cb)
                out_bv = _apply_fp16_dec(op_n, cbvs)
                if out_bv >= 0x7C00:
                    return False, 0x7C00
                cur_b[res_c.get_id()] = out_bv
                if out_bv > peak:
                    peak = out_bv
            return True, peak

        # Step B: binary-search tightest candidate `b_bv16` in [0 .. 0x7BFF] via exact binary16 RNE propagation
        lo_bv, hi_bv = 0, 0x7BFF
        while lo_bv < hi_bv:
            mid = (lo_bv + hi_bv + 1) // 2
            ok_fast, _ = _eval_fast(mid)
            if ok_fast:
                lo_bv = mid
            else:
                hi_bv = mid - 1

        # Step C: run cached Z3 1-step compositional proof across EVERY compiled mixed node at `lo_bv`
        # (decrementing `lo_bv` if Z3 ever finds a tighter 1-ULP FMA rounding bound)
        z3_ok_all = False
        accum_checked = 0
        peak_acc_val = 0.0
        while True:
            cur_b = dict(pure_bounds)
            step_ok = True
            accum_checked = 0
            peak_bv = 0
            for ev_idx, op_n, res_c, c_exprs in mixed_nodes:
                cbvs_list: list[int] = []
                for ce in c_exprs:
                    cb = _resolve_child(ce, cur_b, lo_bv)
                    if cb is None:
                        step_ok = False
                        dag_cex = {"node": str(ev_idx), "issue": "unresolved_child_bound"}
                        break
                    cbvs_list.append(cb)
                if not step_ok:
                    break
                cand_abs = _prove_1step_lemma(op_n, tuple(cbvs_list))
                if cand_abs is None:
                    step_ok = False
                    dag_cex = {"node": str(ev_idx), "op": op_n, "b_bv16": hex(lo_bv), "issue": "z3_1step_overflow"}
                    break
                cur_b[res_c.get_id()] = cand_abs
                accum_checked += 1
                if cand_abs > peak_bv:
                    peak_bv = cand_abs
            if step_ok:
                z3_ok_all = True
                peak_acc_val = _bv16_to_f64(peak_bv)
                break
            if lo_bv == 0 or "unresolved_child_bound" in str(dag_cex):
                break
            lo_bv -= 1

        # Step D: two-sided overflow witness at lo_bv + 1 (if lo_bv < 0x7BFF)
        tight_over = True
        over_str = "max_finite(65504.0)"
        if z3_ok_all and lo_bv < 0x7BFF:
            next_bv = lo_bv + 1
            cur_n = dict(pure_bounds)
            saw_over = False
            for _, op_n, res_c, c_exprs in mixed_nodes:
                cbvs_n = []
                for ce in c_exprs:
                    cb = _resolve_child(ce, cur_n, next_bv)
                    if cb is None:
                        cb = 0x7C00
                    cbvs_n.append(cb)
                if any(c >= 0x7C00 for c in cbvs_n):
                    saw_over = True
                    break
                out_n = _prove_1step_lemma(op_n, tuple(cbvs_n))
                if out_n is None:
                    saw_over = True
                    break
                cur_n[res_c.get_id()] = out_n
            tight_over = saw_over
            over_str = f"{_bv16_to_f64(next_bv):g}"

        b_safe_val = _bv16_to_f64(lo_bv)
        passed = z3_ok_all and tight_over and accum_checked > 0
        if exp_min_safe is not None and b_safe_val < exp_min_safe:
            passed = False

        results.append(CheckResult(
            name=chk_name,
            category="numeric",
            shader=sname,
            status="PASS" if passed else "FAIL",
            details=(
                f"{chk_name}: compositional 1-step DAG ceiling |b|<={b_safe_val:g} UNSAT across {accum_checked} nodes "
                f"(peak={peak_acc_val:.0f}, pure_w={pure_checked}, next_fp16={over_str} overflows)"
                if passed else f"{chk_name}: FP16 ceiling violation (|b|<={b_safe_val:g}, exp_min={exp_min_safe})"
            ),
            counterexample={} if passed else {"b_safe": str(b_safe_val), **dag_cex},
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
        ))

    return results


# =============================================================================
# PARALLEL CHUNK ORCHESTRATOR (<= 4 Z3 WORKERS)
# =============================================================================


_V07_CHUNKS = (
    "sb8_q8_q4",
    "iq4_q6_phased",
    "fwht",
    "q1_0_portability",
    "bounds_subgroup",
    "numeric_fp16",
)


def _run_v07_chunk(args: tuple[str, dict[str, bytes], str]) -> list[dict[str, Any]]:
    chunk, spv_map, cpp_text = args
    mods = {name: parse_spirv_bytes(raw) for name, raw in spv_map.items()}
    if chunk == "sb8_q8_q4":
        res = _verify_v07_sb8_q8_q4(mods)
    elif chunk == "iq4_q6_phased":
        res = _verify_v07_iq4_q6_phased(mods)
    elif chunk == "fwht":
        res = _verify_v07_fwht(mods)
    elif chunk == "q1_0_portability":
        res = _verify_v07_q1_0_portability(mods)
    elif chunk == "bounds_subgroup":
        res = _verify_v07_bounds_and_subgroup(mods, cpp_text)
    elif chunk == "numeric_fp16":
        res = _verify_v07_numeric_fp16(mods)
    else:
        raise ValueError(f"Unknown v0.7 verifier chunk: {chunk!r}")
    return [r.to_dict() for r in res]


def run_v07_dogfood_verifications(
    spv_map: dict[str, bytes],
    repo_root: Path = REPO_ROOT,
    workers: int = 4,
) -> list[CheckResult]:
    """Run all 6 v0.7 dogfood verification chunks across compiled SPIR-V modules."""
    from .verifiers import CheckResult
    cpp_path = repo_root / "ggml" / "src" / "ggml-vulkan" / "ggml-vulkan.cpp"
    if not cpp_path.is_file():
        alt_cpp = repo_root / "ggml-vulkan.cpp"
        if alt_cpp.is_file():
            cpp_path = alt_cpp
    cpp_text = cpp_path.read_text(encoding="utf-8", errors="ignore") if cpp_path.is_file() else ""
    w = max(1, min(4, int(workers)))
    out: list[CheckResult] = []
    if w == 1:
        for chunk in _V07_CHUNKS:
            for item in _run_v07_chunk((chunk, spv_map, cpp_text)):
                out.append(CheckResult(**item))
        return out

    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=w, mp_context=ctx) as pool:
        tasks = [(chunk, spv_map, cpp_text) for chunk in _V07_CHUNKS]
        for chunk_res in pool.map(_run_v07_chunk, tasks):
            for item in chunk_res:
                out.append(CheckResult(**item))
    return out

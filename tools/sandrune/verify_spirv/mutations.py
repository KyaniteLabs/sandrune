"""
Real Compiled-GLSL Mutation Anti-Vacuity Self-Tests.

Every self-test mutates REAL Sandrune `.comp` shader source (or specializes real
unmodified compiled binaries at unsafe configs), compiles via `glslc` + `spirv-val`,
lifts through `SpvSymbolicLifter`, and proves the verifier kills each injected bug
with a concrete Z3 `SAT` counterexample (zero fuzz theater).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
import time
from typing import Any

from .compiler import (
    DEFAULT_SHADER_DIR,
    PC_MUL_MAT_VEC,
    PC_MUL_MM,
    REPO_ROOT,
    SANDRUNE_SHADERS,
    CompiledShader,
    compile_glsl_source,
    compile_shaders,
)


@dataclass
class MutationResult:
    name: str
    shader: str
    mutation_desc: str
    compiled_ok: bool
    spirv_val_ok: bool
    killed: bool
    verifier_status: str
    detection_method: str = "z3_explicit_sat"
    counterexample: dict[str, Any] = field(default_factory=dict)
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["elapsed_ms"] = round(self.elapsed_ms, 2)
        return d


def _mutate_exact(src: str, replacements: list[tuple[str, str]], label: str) -> str:
    out = src
    for target, repl in replacements:
        if target not in out:
            raise AssertionError(f"Mutation {label}: expected substring not found: {target!r}")
        out = out.replace(target, repl)
    return out


def compile_mutated_shaders(
    shader_dir: Path = DEFAULT_SHADER_DIR,
    workers: int = 4,
) -> dict[str, CompiledShader]:
    """
    Compile all real mutated GLSL shaders (+ unmodified baseline binaries needed for
    unsafe-specialization / unportable-subgroup self-tests) using `glslc` + `spirv-val`.
    """
    capped_workers = max(1, min(int(workers), 4))

    q4k_src = (shader_dir / "mul_mat_vec_q4_k.comp").read_text(encoding="utf-8")
    q8_src = (shader_dir / "mul_mat_vec.comp").read_text(encoding="utf-8")
    mm_src = (shader_dir / "mul_mm.comp").read_text(encoding="utf-8")
    q1_src = (shader_dir / "mul_mat_vec_q1_0_pc.comp").read_text(encoding="utf-8")

    tasks: list[tuple[str, str, dict[str, str], bool]] = [
        (
            "mut_q4_k_hi_nibble_scale",
            _mutate_exact(
                q4k_src,
                [("0x54005400u", "0x64006400u"), ("f16vec2(-64.0)", "f16vec2(-1024.0)")],
                "mut_q4_k_hi_nibble_scale",
            ),
            SANDRUNE_SHADERS["mul_mat_vec_q4_k_f32_sg"].defines,
            True,
        ),
        (
            "mut_q4_k_hi_nibble_nan",
            _mutate_exact(
                q4k_src,
                [("0x54005400u", "0x7C007C00u")],
                "mut_q4_k_hi_nibble_nan",
            ),
            SANDRUNE_SHADERS["mul_mat_vec_q4_k_f32_sg"].defines,
            True,
        ),
        (
            "mut_q8_0_sign_xor",
            _mutate_exact(
                q8_src,
                [("^ 0x8080u", "^ 0x8000u")],
                "mut_q8_0_sign_xor",
            ),
            SANDRUNE_SHADERS["mul_mat_vec_q8_0_f32_sg"].defines,
            True,
        ),
        (
            "mut_mul_mm_missing_bn_guard",
            _mutate_exact(
                mm_src,
                [("if (loadc_b + l < BN) {", "if (true) {")],
                "mut_mul_mm_missing_bn_guard",
            ),
            SANDRUNE_SHADERS["mul_mm_quant_f16_cm1_f16acc"].defines,
            False,
        ),
        (
            "mut_q1_0_pc_sign_flip",
            _mutate_exact(
                q1_src,
                [("-bitCount(w & p47.w)", "+bitCount(w & p47.w)")],
                "mut_q1_0_pc_sign_flip",
            ),
            SANDRUNE_SHADERS["mul_mat_vec_q1_0_pc_sg"].defines,
            True,
        ),
    ]

    compiled: dict[str, CompiledShader] = {}

    def _compile_one(item: tuple[str, str, dict[str, str], bool]) -> tuple[str, CompiledShader]:
        mname, src, defs, opt = item
        cs = compile_glsl_source(
            src,
            name=mname,
            defines=defs,
            include_dir=shader_dir,
            target_env="vulkan1.2",
            optimize=opt,
        )
        return mname, cs

    with ThreadPoolExecutor(max_workers=capped_workers) as pool:
        for mname, cs in pool.map(_compile_one, tasks):
            compiled[mname] = cs

    # Include unmodified compiled binaries used to demonstrate catching unsafe specialization / subgroup sizes
    base_needed = compile_shaders(
        names=["mul_mm_iq4_xs_f16_cm1_f16acc", "mul_mat_vec_q1_0_pc_sg"],
        shader_dir=shader_dir,
        workers=capped_workers,
    )
    compiled["mut_mul_mm_iq4_xs_bk64"] = base_needed["mul_mm_iq4_xs_f16_cm1_f16acc"]
    compiled["mut_q1_0_pc_subgroup_nonportable"] = base_needed["mul_mat_vec_q1_0_pc_sg"]
    return compiled


def verify_mutated_spvs(
    spv_map: dict[str, bytes],
    repo_root: Path = REPO_ROOT,
) -> list[MutationResult]:
    """
    Run the formal verifier checks on each compiled mutated SPIR-V binary and prove
    every single injected bug is killed (`killed == True`) with a concrete counterexample.
    """
    import z3
    from . import fp16_smt as fsmt
    from .lifter import SpvSymbolicLifter, SymbolicEnv, _as_bv, _try_concrete_int
    from .spv_parser import parse_spirv_bytes
    from .verifiers import (
        _bv8_read,
        _check_wg_bounds,
        _concrete_mm_pcs,
        _fp_mismatch,
        _is_explicit_sat,
        _prove_unsat,
        verify_subgroup_portability,
    )

    results: list[MutationResult] = []
    mem_a = z3.Array("mem_b0", z3.BitVecSort(32), z3.BitVecSort(8))
    mem_b = z3.Array("mem_b1", z3.BitVecSort(32), z3.BitVecSort(8))

    # 1) mut_q4_k_hi_nibble_scale: 0x54005400/-64.0 -> 0x64006400/-1024.0
    t0 = time.monotonic()
    mod_q4_scale = parse_spirv_bytes(spv_map["mut_q4_k_hi_nibble_scale"])
    env_q4 = SymbolicEnv(
        push_constants={"p.ncols": 256, "p.stride_d": 1024, "p.batch_stride_a": 0, "p.batch_stride_b": 0, "p.batch_stride_d": 0, "p.fusion_flags": 0, "p.base_work_group_y": 0},
        pc_fields=PC_MUL_MAT_VEC, subgroup_size=32, num_subgroups=2, subgroup_id=0,
        subgroup_local_invocation_id=0, workgroup_id=(0, 0, 0), local_invocation_id=(0, 0, 0),
        symbolic_bindings={0: mem_a, 1: mem_b},
    )
    tr_q4s = SpvSymbolicLifter(mod_q4_scale, {0: 64, 1: 1, 2: 1}, env_q4).lift_entry()
    fadds_q4s = [ev for ev in tr_q4s.float_ops if ev.op == "FAdd" and ev.width == 16 and isinstance(ev.result_val, tuple)]
    killed_q4s = False
    cex_q4s: dict[str, Any] = {}
    if len(fadds_q4s) == 16:
        # Check high-nibble decode event (index 2) against exact unsigned nibble
        ev_hi = fadds_q4s[2]
        raw_byte = _bv8_read(mem_a, 16)
        nib_hi = z3.LShR(raw_byte, 4)
        ref_hi = z3.fpUnsignedToFP(fsmt.rne(), z3.ZeroExt(24, nib_hi), z3.Float16())
        ok_hi, cex_q4s = _prove_unsat([_fp_mismatch(ev_hi.result_val[0], ref_hi)])
        killed_q4s = _is_explicit_sat(ok_hi, cex_q4s)
    results.append(MutationResult(
        name="mut_q4_k_hi_nibble_scale",
        shader="mul_mat_vec_q4_k.comp",
        mutation_desc="0x54005400u / -64.0 -> 0x64006400u / -1024.0 (16x high-nibble corruption)",
        compiled_ok=True,
        spirv_val_ok=True,
        killed=killed_q4s,
        verifier_status="FAIL" if killed_q4s else "PASS",
        counterexample=cex_q4s,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))

    # 2) mut_q4_k_hi_nibble_nan: 0x54005400u -> 0x7C007C00u
    t0 = time.monotonic()
    mod_q4_nan = parse_spirv_bytes(spv_map["mut_q4_k_hi_nibble_nan"])
    tr_q4n = SpvSymbolicLifter(mod_q4_nan, {0: 64, 1: 1, 2: 1}, env_q4).lift_entry()
    killed_q4n = False
    cex_q4n: dict[str, Any] = {}
    for bc in tr_q4n.bitcasts:
        if bc.dst_type_desc != "v2half":
            continue
        bad = z3.Or(
            fsmt.bv16_is_nan_or_inf(z3.Extract(15, 0, bc.src_bv32)),
            fsmt.bv16_is_nan_or_inf(z3.Extract(31, 16, bc.src_bv32)),
        )
        ok_nan, c_nan = _prove_unsat([bc.path_cond, bad])
        if _is_explicit_sat(ok_nan, c_nan):
            killed_q4n = True
            cex_q4n = {"word_offset": str(bc.word_offset), **c_nan}
            break
    results.append(MutationResult(
        name="mut_q4_k_hi_nibble_nan",
        shader="mul_mat_vec_q4_k.comp",
        mutation_desc="0x54005400u -> 0x7C007C00u (injects FP16 NaN/Inf exponent 0x1F in bitcast)",
        compiled_ok=True,
        spirv_val_ok=True,
        killed=killed_q4n,
        verifier_status="FAIL" if killed_q4n else "PASS",
        counterexample=cex_q4n,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))

    # 3) mut_q8_0_sign_xor: ^ 0x8080u -> ^ 0x8000u
    t0 = time.monotonic()
    mod_q8_mut = parse_spirv_bytes(spv_map["mut_q8_0_sign_xor"])
    tr_q8m = SpvSymbolicLifter(mod_q8_mut, {0: 64, 1: 1, 2: 1}, env_q4).lift_entry()
    fadds_q8m = [ev for ev in tr_q8m.float_ops if ev.op == "FAdd" and ev.width == 16 and isinstance(ev.result_val, tuple)]
    killed_q8m = False
    cex_q8m: dict[str, Any] = {}
    if fadds_q8m:
        raw_b0 = _bv8_read(mem_a, 2)
        ref_q8 = z3.fpSignedToFP(fsmt.rne(), raw_b0, z3.Float16())
        dec_q8 = fadds_q8m[0].result_val[0] * fsmt.fp16_from_float(128.0)
        ok_q8, cex_q8m = _prove_unsat([_fp_mismatch(dec_q8, ref_q8)])
        killed_q8m = _is_explicit_sat(ok_q8, cex_q8m)
    results.append(MutationResult(
        name="mut_q8_0_sign_xor",
        shader="mul_mat_vec.comp",
        mutation_desc="^ 0x8080u -> ^ 0x8000u (drops low-byte sign flip on int8 weight)",
        compiled_ok=True,
        spirv_val_ok=True,
        killed=killed_q8m,
        verifier_status="FAIL" if killed_q8m else "PASS",
        counterexample=cex_q8m,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))

    # 4) mut_mul_mm_missing_bn_guard: remove if (loadc_b + l < BN) on AGX_64x16_BK32_s (ALIGNED=1, LOAD_VEC_B=8)
    t0 = time.monotonic()
    mod_mm_mut = parse_spirv_bytes(spv_map["mut_mul_mm_missing_bn_guard"])
    spec_s = {0: 128, 1: 64, 2: 16, 3: 32, 4: 16, 5: 16, 6: 1, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 8, 13: 0, 14: 0, 15: 0}
    killed_mm_mut = False
    cex_mm_mut: dict[str, Any] = {}
    for lid_c in (64, 96, 127):
        env_mm_mut = SymbolicEnv(
            push_constants=_concrete_mm_pcs(128, 128, 32, is_id=False),
            pc_fields=PC_MUL_MM,
            subgroup_size=32, num_subgroups=4, subgroup_id=lid_c // 32, subgroup_local_invocation_id=lid_c % 32,
            workgroup_id=(0, 0, 0), local_invocation_id=(lid_c, 0, 0),
            max_dynamic_iters=1,
        )
        tr_mm_mut = SpvSymbolicLifter(mod_mm_mut, spec_s, env_mm_mut).lift_entry()
        ok_mm_mut, cex_mm_c, _n_chk = _check_wg_bounds(tr_mm_mut, [])
        if _is_explicit_sat(ok_mm_mut, cex_mm_c):
            killed_mm_mut = True
            cex_mm_mut = {"lid": str(lid_c), **cex_mm_c}
            break
    results.append(MutationResult(
        name="mut_mul_mm_missing_bn_guard",
        shader="mul_mm.comp",
        mutation_desc="if (loadc_b + l < BN) -> if (true) on AGX_64x16_BK32_s ALIGNED=1 (OOB buf_b_rm write)",
        compiled_ok=True,
        spirv_val_ok=True,
        killed=killed_mm_mut,
        verifier_status="FAIL" if killed_mm_mut else "PASS",
        counterexample=cex_mm_mut,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))

    # 5) mut_mul_mm_iq4_xs_bk64: specialize real mul_mm_iq4_xs_f16_cm1_f16acc at BK=64
    t0 = time.monotonic()
    mod_iq64 = parse_spirv_bytes(spv_map["mut_mul_mm_iq4_xs_bk64"])
    spec_iq64 = {0: 512, 1: 128, 2: 128, 3: 64, 4: 32, 5: 32, 6: 1, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 0, 13: 0, 14: 0}
    kp_rows: dict[int, list[int]] = {}
    all_kps: list[int] = []
    for row in range(8):
        env_iq = SymbolicEnv(push_constants={"p.M": 128, "p.N": 128, "p.K": 256, "p.stride_a": 256}, pc_fields=PC_MUL_MM, symbolic_bindings={0: mem_a, 1: mem_b})
        tr_iq = SpvSymbolicLifter(mod_iq64, spec_iq64, env_iq).lift_function("load_a_to_shmem(", [0, row, 0, 0, 0, 256])
        kps = [_try_concrete_int(w.indices[0]) for w in tr_iq.wg_accesses if w.kind == "store" and w.var_name == "buf_a"]
        kp_rows[row] = [k for k in kps if k is not None]
        all_kps.extend(kp_rows[row])
    killed_iq64 = len(all_kps) == 32 and len(set(all_kps)) < 32
    cex_iq64 = {"kp_total": len(all_kps), "kp_unique": len(set(all_kps)), "row0": kp_rows.get(0), "row4": kp_rows.get(4)}
    results.append(MutationResult(
        name="mut_mul_mm_iq4_xs_bk64",
        shader="mul_mm.comp (DATA_A_IQ4_XS)",
        mutation_desc="Specialize mul_mm_iq4_xs at SpecId BK=64 -> shmem k_pair store collision",
        compiled_ok=True,
        spirv_val_ok=True,
        killed=killed_iq64,
        verifier_status="FAIL" if killed_iq64 else "PASS",
        detection_method="concrete_shmem_collision",
        counterexample=cex_iq64,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))

    # 6) mut_q1_0_pc_sign_flip: -bitCount(w & p47.w) -> +bitCount(w & p47.w)
    t0 = time.monotonic()
    mod_q1_mut = parse_spirv_bytes(spv_map["mut_q1_0_pc_sign_flip"])
    env_q1m = SymbolicEnv(
        push_constants={"p.ncols": 1024, "p.stride_d": 1, "p.batch_stride_a": 0, "p.batch_stride_b": 0, "p.batch_stride_d": 0, "p.fusion_flags": 0, "p.base_work_group_y": 0},
        pc_fields=PC_MUL_MAT_VEC, subgroup_size=32, num_subgroups=1, subgroup_id=0, subgroup_local_invocation_id=0,
        workgroup_id=(0, 0, 0), local_invocation_id=(0, 0, 0), symbolic_bindings={0: mem_a, 1: mem_b},
    )
    tr_q1m = SpvSymbolicLifter(mod_q1_mut, {0: 32, 1: 1, 2: 1, 3: 1, 4: 8}, env_q1m).lift_entry()
    stofs_q1m = [ev for ev in tr_q1m.i2f_ops if ev.signed]
    killed_q1m = False
    cex_q1m: dict[str, Any] = {}
    if stofs_q1m:
        tot_raw_m = z3.simplify(_as_bv(stofs_q1m[0].int_val, 32))
        w0_bit = z3.BitVec("w_mut_b0", 1)
        q0_raw = z3.BitVec("qm_0", 8)
        q0_32 = z3.SignExt(24, q0_raw)
        w32_m = z3.If(w0_bit == 1, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32))
        subs_m: list[tuple[z3.ExprRef, z3.ExprRef]] = [
            (_bv8_read(mem_a, bi), z3.Extract(bi * 8 + 7, bi * 8, w32_m)) for bi in range(4)
        ]
        for bit in range(8):
            pw = z3.If(z3.Extract(bit, bit, q0_raw) == 1, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32))
            base = (bit & 3) * 4 if bit < 4 else 16 + (bit - 4) * 4
            for bi in range(4):
                subs_m.append((_bv8_read(mem_b, base + bi), z3.Extract(bi * 8 + 7, bi * 8, pw)))
        tot_sub_m = z3.simplify(z3.substitute(tot_raw_m, *subs_m))
        ref_dot0 = z3.If(w0_bit == 1, q0_32, -q0_32)
        ok_q1m, cex_q1m = _prove_unsat([q0_raw >= -127, q0_raw <= 127, (2 * tot_sub_m - q0_32) != ref_dot0])
        killed_q1m = _is_explicit_sat(ok_q1m, cex_q1m)
    results.append(MutationResult(
        name="mut_q1_0_pc_sign_flip",
        shader="mul_mat_vec_q1_0_pc.comp",
        mutation_desc="-bitCount(w & p47.w) -> +bitCount(w & p47.w) (breaks sign-bit weight -128)",
        compiled_ok=True,
        spirv_val_ok=True,
        killed=killed_q1m,
        verifier_status="FAIL" if killed_q1m else "PASS",
        counterexample=cex_q1m,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))

    # 7) mut_q1_0_pc_subgroup_nonportable: check real mul_mat_vec_q1_0_pc_sg without host guard at {16, 64}
    t0 = time.monotonic()
    mod_sg_q1 = parse_spirv_bytes(spv_map["mut_q1_0_pc_subgroup_nonportable"])
    sg_res = verify_subgroup_portability({"mul_mat_vec_q1_0_pc_sg": mod_sg_q1}, cpp_text="")
    sg_cex = sg_res[0].counterexample if sg_res else {}
    c16 = sg_cex.get("16", {})
    c64 = sg_cex.get("64", {})
    killed_sg = (
        len(sg_res) == 1
        and sg_res[0].status == "FAIL"
        and isinstance(c16, dict)
        and "z3_status" not in c16
        and isinstance(c64, dict)
        and "z3_status" not in c64
        and "lane_a" in c64
        and "lane_b" in c64
    )
    results.append(MutationResult(
        name="mut_q1_0_pc_subgroup_nonportable",
        shader="mul_mat_vec_q1_0_pc.comp",
        mutation_desc="Remove ggml-vulkan.cpp subgroup_size==32 guard -> fails SubgroupSize={16,64}",
        compiled_ok=True,
        spirv_val_ok=True,
        killed=killed_sg,
        verifier_status=sg_res[0].status if sg_res else "ERROR",
        detection_method="subgroup_unsat_and_explicit_sat",
        counterexample=sg_cex,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    ))

    return results

"""
CEGIS (Counterexample-Guided Inductive Synthesis) Bit-Hack Synthesizer
with Closed-Loop Compiled-SPIR-V Verification.

Synthesizes shorter / zero-i2f / branchless ALU bit-hack sequences using a
Z3-backed Synth-Verify loop with iterative deepening (`L = 1, 2, ...`):
  1. `q8_0_matvec_unpack`: 16-bit signed byte pair -> scaled f16vec2 (/128)
  2. `q8_0_mm_unpack`: 16-bit signed byte pair -> unscaled f16vec2
  3. `q4_k_hi_nibble_fp16`: 32-bit word high-nibble pair -> f16vec2 (synthesizes bit-hack + FP16 bias!)
  4. `q4_k_mm_q23_pair`: pre-masked bytes 2..3 -> f16vec2 (bitwise & IMul variants)
  5. `q5_0_qh_scatter`: 4-bit qh -> bits {4, 12, 20, 28}
  6. `q1_0_sign_pair_branchless`: 2-bit weight pair -> branchless sign-bit pair

Then emits real GLSL compute shaders for BOTH baseline and synthesized
candidate, compiles both via `glslc -O` + `spirv-val`, lifts both compiled
SPIR-V binaries through `SpvSymbolicLifter`, proves bit-exact equivalence in Z3,
and reports exact compiled SPIR-V ALU instruction count reductions.
"""

from __future__ import annotations

import struct
import time
from dataclasses import dataclass, field
from typing import Any, Callable

try:
    import z3
    from . import fp16_smt as fsmt
    from .lifter import SpvSymbolicLifter, SymbolicEnv
except ModuleNotFoundError:  # pragma: no cover - local CPU-only host without z3
    z3 = None  # type: ignore[assignment]
    fsmt = None  # type: ignore[assignment]
    SpvSymbolicLifter = None  # type: ignore[assignment,misc]
    SymbolicEnv = None  # type: ignore[assignment,misc]

from .compiler import CompiledShader, compile_glsl_source
from .spv_parser import count_spirv_alu_stats, parse_spirv_bytes

OP_AND_IMM = 0
OP_OR_IMM = 1
OP_XOR_IMM = 2
OP_SHL_IMM = 3
OP_LSHR_IMM = 4
OP_ADD_IMM = 5
OP_MUL_IMM = 6
OP_OR_REG = 7
OP_AND_REG = 8
OP_XOR_REG = 9

BITWISE_OPS = (OP_AND_IMM, OP_OR_IMM, OP_XOR_IMM, OP_SHL_IMM, OP_LSHR_IMM, OP_OR_REG, OP_AND_REG, OP_XOR_REG)
ALL_ALU_OPS = (OP_AND_IMM, OP_OR_IMM, OP_XOR_IMM, OP_SHL_IMM, OP_LSHR_IMM, OP_ADD_IMM, OP_MUL_IMM, OP_OR_REG, OP_AND_REG, OP_XOR_REG)

OP_NAMES = {
    OP_AND_IMM: "AND_IMM",
    OP_OR_IMM: "OR_IMM",
    OP_XOR_IMM: "XOR_IMM",
    OP_SHL_IMM: "SHL_IMM",
    OP_LSHR_IMM: "LSHR_IMM",
    OP_ADD_IMM: "ADD_IMM",
    OP_MUL_IMM: "MUL_IMM",
    OP_OR_REG: "OR_REG",
    OP_AND_REG: "AND_REG",
    OP_XOR_REG: "XOR_REG",
}


@dataclass(frozen=True)
class SynthInsn:
    op: int
    src1: int
    src2_or_imm: int

    def format_glsl(self, var_names: list[str]) -> str:
        s1 = var_names[self.src1]
        if self.op == OP_AND_IMM:
            return f"({s1} & 0x{self.src2_or_imm:08x}u)"
        if self.op == OP_OR_IMM:
            return f"({s1} | 0x{self.src2_or_imm:08x}u)"
        if self.op == OP_XOR_IMM:
            return f"({s1} ^ 0x{self.src2_or_imm:08x}u)"
        if self.op == OP_SHL_IMM:
            return f"({s1} << {self.src2_or_imm}u)"
        if self.op == OP_LSHR_IMM:
            return f"({s1} >> {self.src2_or_imm}u)"
        if self.op == OP_ADD_IMM:
            return f"({s1} + 0x{self.src2_or_imm:08x}u)"
        if self.op == OP_MUL_IMM:
            return f"({s1} * 0x{self.src2_or_imm:08x}u)"
        s2 = var_names[self.src2_or_imm]
        if self.op == OP_OR_REG:
            return f"({s1} | {s2})"
        if self.op == OP_AND_REG:
            return f"({s1} & {s2})"
        if self.op == OP_XOR_REG:
            return f"({s1} ^ {s2})"
        raise ValueError(self.op)


@dataclass
class CegisTarget:
    name: str
    description: str
    shader_ref: str
    cost_model: str  # "bitwise_only" | "spirv_alu"
    allowed_ops: tuple[int, ...]
    max_len: int
    fp16_bias: float | None  # None => pure bv32 target, float => fixed bias, "synth" => handled by fp16_bias_synth
    synth_bias: bool
    input_mask: int
    seed_examples: list[int]
    baseline_glsl_expr: str
    baseline_bias_expr: str | None
    z3_precond: Callable[[z3.BitVecRef], z3.BoolRef]
    z3_spec: Callable[[z3.BitVecRef], Any]  # returns bv32 or (fp16_lo, fp16_hi)


@dataclass
class CegisResult:
    name: str
    description: str
    shader_ref: str
    cost_model: str
    proven: bool
    minimal_unsat_len: int
    synthesized_len: int
    instructions: list[SynthInsn]
    glsl_expr: str
    bias_fp16: float | None
    bias_bv16: int | None
    baseline_glsl_expr: str
    baseline_bias_expr: str | None
    cegis_iters: int
    counterexamples: list[int]
    synth_elapsed_ms: float
    minimality_scope: str = ""
    # Closed-loop compiled SPIR-V fields (populated by closed-loop verification)
    spv_verified: bool = False
    spv_baseline_ops: dict[str, int] = field(default_factory=dict)
    spv_cand_ops: dict[str, int] = field(default_factory=dict)
    spv_details: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "shader_ref": self.shader_ref,
            "cost_model": self.cost_model,
            "proven": self.proven,
            "minimal_unsat_len": self.minimal_unsat_len,
            "synthesized_len": self.synthesized_len,
            "instructions": [
                {"op": ins.op, "src1": ins.src1, "src2_or_imm": ins.src2_or_imm}
                for ins in self.instructions
            ],
            "glsl_expr": self.glsl_expr,
            "bias_fp16": self.bias_fp16,
            "bias_bv16": self.bias_bv16,
            "baseline_glsl_expr": self.baseline_glsl_expr,
            "baseline_bias_expr": self.baseline_bias_expr,
            "cegis_iters": self.cegis_iters,
            "counterexamples": [hex(c) for c in self.counterexamples],
            "synth_elapsed_ms": round(self.synth_elapsed_ms, 2),
            "minimality_scope": self.minimality_scope,
            "spv_verified": self.spv_verified,
            "spv_baseline_ops": self.spv_baseline_ops,
            "spv_cand_ops": self.spv_cand_ops,
            "spv_details": self.spv_details,
        }

    @classmethod
    def from_dict(cls, item: dict[str, Any]) -> "CegisResult":
        cp = dict(item)
        cp["instructions"] = [
            ins if isinstance(ins, SynthInsn) else SynthInsn(**ins)
            for ins in cp.get("instructions", [])
        ]
        cp["counterexamples"] = [
            int(c, 16) if isinstance(c, str) else int(c)
            for c in cp.get("counterexamples", [])
        ]
        return cls(**cp)


def _eval_insn_z3(
    op: z3.BitVecRef,
    src1_val: z3.BitVecRef,
    src2_val: z3.BitVecRef,
    imm: z3.BitVecRef,
    slot_ops: tuple[int, ...] = ALL_ALU_OPS,
) -> z3.BitVecRef:
    sh_amt = z3.ZeroExt(27, z3.Extract(4, 0, imm))
    builders = {
        OP_AND_IMM: lambda: src1_val & imm,
        OP_OR_IMM: lambda: src1_val | imm,
        OP_XOR_IMM: lambda: src1_val ^ imm,
        OP_SHL_IMM: lambda: src1_val << sh_amt,
        OP_LSHR_IMM: lambda: z3.LShR(src1_val, sh_amt),
        OP_ADD_IMM: lambda: src1_val + imm,
        OP_MUL_IMM: lambda: src1_val * imm,
        OP_OR_REG: lambda: src1_val | src2_val,
        OP_AND_REG: lambda: src1_val & src2_val,
        OP_XOR_REG: lambda: src1_val ^ src2_val,
    }
    if len(slot_ops) == 1:
        return builders[slot_ops[0]]()
    res = builders[slot_ops[-1]]()
    for code in reversed(slot_ops[:-1]):
        res = z3.If(op == code, builders[code](), res)
    return res


def _eval_prog_concrete(insns: list[SynthInsn], x_val: int) -> int:
    regs = [x_val & 0xFFFFFFFF]
    for ins in insns:
        a = regs[ins.src1]
        if ins.op == OP_AND_IMM:
            v = a & ins.src2_or_imm
        elif ins.op == OP_OR_IMM:
            v = a | ins.src2_or_imm
        elif ins.op == OP_XOR_IMM:
            v = a ^ ins.src2_or_imm
        elif ins.op == OP_SHL_IMM:
            v = (a << (ins.src2_or_imm & 31)) & 0xFFFFFFFF
        elif ins.op == OP_LSHR_IMM:
            v = (a & 0xFFFFFFFF) >> (ins.src2_or_imm & 31)
        elif ins.op == OP_ADD_IMM:
            v = (a + ins.src2_or_imm) & 0xFFFFFFFF
        elif ins.op == OP_MUL_IMM:
            v = (a * ins.src2_or_imm) & 0xFFFFFFFF
        elif ins.op == OP_OR_REG:
            v = a | regs[ins.src2_or_imm]
        elif ins.op == OP_AND_REG:
            v = a & regs[ins.src2_or_imm]
        elif ins.op == OP_XOR_REG:
            v = a ^ regs[ins.src2_or_imm]
        else:
            raise ValueError(ins.op)
        regs.append(v & 0xFFFFFFFF)
    return regs[-1]


def _eval_prog_z3(insns: list[SynthInsn], x: z3.BitVecRef) -> z3.BitVecRef:
    regs: list[z3.BitVecRef] = [x]
    for ins in insns:
        a = regs[ins.src1]
        imm = z3.BitVecVal(ins.src2_or_imm, 32)
        if ins.op == OP_AND_IMM:
            v = a & imm
        elif ins.op == OP_OR_IMM:
            v = a | imm
        elif ins.op == OP_XOR_IMM:
            v = a ^ imm
        elif ins.op == OP_SHL_IMM:
            v = a << (ins.src2_or_imm & 31)
        elif ins.op == OP_LSHR_IMM:
            v = z3.LShR(a, ins.src2_or_imm & 31)
        elif ins.op == OP_ADD_IMM:
            v = a + imm
        elif ins.op == OP_MUL_IMM:
            v = a * imm
        elif ins.op == OP_OR_REG:
            v = a | regs[ins.src2_or_imm]
        elif ins.op == OP_AND_REG:
            v = a & regs[ins.src2_or_imm]
        elif ins.op == OP_XOR_REG:
            v = a ^ regs[ins.src2_or_imm]
        else:
            raise ValueError(ins.op)
        regs.append(v)
    return regs[-1]


def _prog_to_glsl(insns: list[SynthInsn], input_name: str = "x") -> str:
    exprs = [input_name]
    for ins in insns:
        exprs.append(ins.format_glsl(exprs))
    return exprs[-1]


def _compute_demanded_input_mask(target: CegisTarget) -> tuple[int, list[SynthInsn]]:
    """
    Probe each input bit b in 0..31 in Z3 to determine the exact demanded input
    bitmask M_in and derive concrete slot-0 bit-extraction pre-ops (`x & M_in`, `x >> tz`).
    """
    x = z3.BitVec("xdem", 32)
    mask = 0
    for b in range(32):
        xf = x ^ z3.BitVecVal(1 << b, 32)
        sx = target.z3_spec(x)
        sf = target.z3_spec(xf)
        if isinstance(sx, tuple):
            diff = z3.Or(
                z3.If(z3.fpIsNaN(sx[0]), z3.Not(z3.fpIsNaN(sf[0])), z3.fpNEQ(sx[0], sf[0])),
                z3.If(z3.fpIsNaN(sx[1]), z3.Not(z3.fpIsNaN(sf[1])), z3.fpNEQ(sx[1], sf[1])),
            )
        else:
            diff = sx != sf
        s = z3.Solver()
        s.set("timeout", 2000)
        s.add(target.z3_precond(x), target.z3_precond(xf), diff)
        if s.check() != z3.unsat:
            mask |= 1 << b

    pre_ops: list[SynthInsn] = []
    if 0 < mask < 0xFFFFFFFF:
        pre_ops.append(SynthInsn(OP_AND_IMM, 0, mask))
    if mask != 0:
        tz = (mask & -mask).bit_length() - 1
        if tz > 0:
            s_tz = z3.Solver()
            s_tz.set("timeout", 2000)
            hi_clear = (~(mask >> tz)) & 0xFFFFFFFF
            s_tz.add(target.z3_precond(x), (z3.LShR(x, tz) & z3.BitVecVal(hi_clear, 32)) != 0)
            if s_tz.check() == z3.unsat:
                pre_ops.insert(0, SynthInsn(OP_LSHR_IMM, 0, tz))
    return mask, pre_ops


def _cegis_loop_partition(
    target: CegisTarget,
    length: int,
    slot_allowed: list[tuple[int, ...]],
    timeout_ms: int,
    fixed_slot0: SynthInsn | None = None,
    max_iters: int = 24,
) -> tuple[str, tuple[list[SynthInsn], int | None, int, list[int]] | None]:
    """Run pure-QF_BV CEGIS synthesis for fixed per-slot opcode sets."""
    examples = list(target.seed_examples)
    cexs: list[int] = []
    iters = 0
    t_part_start = time.monotonic()
    part_budget_s = max(1.0, (timeout_ms * 2) / 1000.0)

    while True:
        if iters >= max_iters or (time.monotonic() - t_part_start) > part_budget_s:
            return "unknown", None
        iters += 1
        s_synth = z3.Solver()
        s_synth.set("timeout", timeout_ms)

        op_vars = [z3.BitVec(f"op_{i}", 4) for i in range(length)]
        src1_vars = [z3.BitVec(f"s1_{i}", 4) for i in range(length)]
        src2_vars = [z3.BitVec(f"s2_{i}", 4) for i in range(length)]
        imm_vars = [z3.BitVec(f"imm_{i}", 32) for i in range(length)]
        bias_exp = z3.BitVec("bias_exp", 5) if target.synth_bias else None
        bias_bv = (
            z3.Concat(z3.BitVecVal(1, 1), bias_exp, z3.BitVecVal(0, 10))
            if bias_exp is not None
            else None
        )

        reg_ops = (OP_OR_REG, OP_AND_REG, OP_XOR_REG)

        for i in range(length):
            if i == 0 and fixed_slot0 is not None:
                s_synth.add(
                    op_vars[0] == fixed_slot0.op,
                    src1_vars[0] == fixed_slot0.src1,
                    src2_vars[0] == 0,
                    imm_vars[0] == z3.BitVecVal(fixed_slot0.src2_or_imm & 0xFFFFFFFF, 32),
                )
                continue

            s_ops = slot_allowed[i]
            if len(s_ops) == 1:
                s_synth.add(op_vars[i] == s_ops[0])
            else:
                s_synth.add(z3.Or(*[op_vars[i] == code for code in s_ops]))
            if i == 1 and fixed_slot0 is not None and s_ops == (OP_MUL_IMM,):
                # Keep `r1 * imm1` strictly linear (concrete * symbolic)
                s_synth.add(src1_vars[i] == 1)
            else:
                s_synth.add(z3.ULT(src1_vars[i], i + 1))

            has_reg = any(c in reg_ops for c in s_ops)
            if has_reg:
                s_synth.add(z3.ULT(src2_vars[i], i + 1))
                is_reg_op = z3.Or(*[op_vars[i] == c for c in s_ops if c in reg_ops])
                s_synth.add(z3.Implies(is_reg_op, z3.ULT(src1_vars[i], src2_vars[i])))
                s_synth.add(z3.Implies(z3.Not(is_reg_op), src2_vars[i] == 0))
            else:
                s_synth.add(src2_vars[i] == 0)

            if OP_SHL_IMM in s_ops or OP_LSHR_IMM in s_ops:
                sh_cs = [op_vars[i] == c for c in s_ops if c in (OP_SHL_IMM, OP_LSHR_IMM)]
                s_synth.add(z3.Implies(z3.Or(*sh_cs), z3.And(imm_vars[i] >= 1, imm_vars[i] <= 31)))
            if OP_AND_IMM in s_ops:
                s_synth.add(z3.Implies(op_vars[i] == OP_AND_IMM, imm_vars[i] != z3.BitVecVal(0xFFFFFFFF, 32)))
            if any(c in (OP_OR_IMM, OP_XOR_IMM, OP_ADD_IMM) for c in s_ops):
                nz_cs = [op_vars[i] == c for c in s_ops if c in (OP_OR_IMM, OP_XOR_IMM, OP_ADD_IMM)]
                s_synth.add(z3.Implies(z3.Or(*nz_cs), imm_vars[i] != 0))
            if OP_MUL_IMM in s_ops:
                s_synth.add(z3.Implies(op_vars[i] == OP_MUL_IMM, z3.And(imm_vars[i] != 0, imm_vars[i] != 1)))

        for j in range(1, length):
            used_later = []
            for k in range(j, length):
                k_ops = slot_allowed[k]
                used_later.append(src1_vars[k] == j)
                if any(c in reg_ops for c in k_ops):
                    is_reg_k = z3.Or(*[op_vars[k] == c for c in k_ops if c in reg_ops])
                    used_later.append(z3.And(is_reg_k, src2_vars[k] == j))
            s_synth.add(z3.Or(*used_later))

        if bias_exp is not None:
            s_synth.add(z3.UGE(bias_exp, 19), z3.ULE(bias_exp, 25))

        for _ex_idx, ex_val in enumerate(examples):
            xv = z3.BitVecVal(ex_val & 0xFFFFFFFF, 32)
            if fixed_slot0 is not None:
                r1 = z3.BitVecVal(_eval_prog_concrete([fixed_slot0], ex_val), 32)
                regs = [xv, r1]
                start_idx = 1
            else:
                regs = [xv]
                start_idx = 0
            for i in range(start_idx, length):
                s1_val = regs[0]
                s2_val = regs[0]
                for r_idx in range(1, i + 1):
                    s1_val = z3.If(src1_vars[i] == r_idx, regs[r_idx], s1_val)
                    if any(c in reg_ops for c in slot_allowed[i]):
                        s2_val = z3.If(src2_vars[i] == r_idx, regs[r_idx], s2_val)
                regs.append(_eval_insn_z3(op_vars[i], s1_val, s2_val, imm_vars[i], slot_allowed[i]))
            out_bv = regs[-1]
            spec_res = target.z3_spec(xv)
            if isinstance(spec_res, tuple) and bias_exp is not None:
                n_lo = z3.Extract(7, 4, xv)
                n_hi = z3.Extract(23, 20, xv)
                sh_a = z3.ZeroExt(11, z3.BitVecVal(25, 5) - bias_exp)
                exp_hi = z3.ZeroExt(11, bias_exp) << 10
                lo16_exp = exp_hi | (z3.ZeroExt(12, n_lo) << sh_a)
                hi16_exp = exp_hi | (z3.ZeroExt(12, n_hi) << sh_a)
                s_synth.add(z3.Extract(15, 0, out_bv) == lo16_exp)
                s_synth.add(z3.Extract(31, 16, out_bv) == hi16_exp)
            elif isinstance(spec_res, tuple):
                lo_fp, hi_fp = fsmt.unpack_float2x16(out_bv)
                bias_f = fsmt.fp16_from_float(target.fp16_bias or 0.0)
                s_synth.add(lo_fp + bias_f == spec_res[0])
                s_synth.add(hi_fp + bias_f == spec_res[1])
            else:
                s_synth.add(out_bv == spec_res)

        res_synth = s_synth.check()
        if res_synth == z3.unsat:
            return "unsat", None
        if res_synth != z3.sat:
            return "unknown", None

        m = s_synth.model()
        insns: list[SynthInsn] = []
        for i in range(length):
            if i == 0 and fixed_slot0 is not None:
                insns.append(fixed_slot0)
                continue
            op_c = m.eval(op_vars[i], model_completion=True).as_long()
            s1_c = m.eval(src1_vars[i], model_completion=True).as_long()
            is_reg = op_c in reg_ops
            s2_imm = (
                m.eval(src2_vars[i], model_completion=True).as_long()
                if is_reg
                else m.eval(imm_vars[i], model_completion=True).as_long()
            )
            insns.append(SynthInsn(op_c, s1_c, s2_imm))

        cand_bias_bv16: int | None = None
        if bias_bv is not None:
            cand_bias_bv16 = m.eval(bias_bv, model_completion=True).as_long()

        s_ver = z3.Solver()
        s_ver.set("timeout", timeout_ms)
        x_sym = z3.BitVec("x_ver", 32)
        s_ver.add(target.z3_precond(x_sym))
        out_sym = _eval_prog_z3(insns, x_sym)
        spec_sym = target.z3_spec(x_sym)
        if isinstance(spec_sym, tuple):
            lo_fp, hi_fp = fsmt.unpack_float2x16(out_sym)
            b_fp = fsmt.bv16_to_fp16(z3.BitVecVal(cand_bias_bv16, 16)) if cand_bias_bv16 is not None else fsmt.fp16_from_float(target.fp16_bias or 0.0)
            s_ver.add(z3.Or(z3.fpNEQ(lo_fp + b_fp, spec_sym[0]), z3.fpNEQ(hi_fp + b_fp, spec_sym[1])))
        else:
            s_ver.add(out_sym != spec_sym)

        vres = s_ver.check()
        if vres == z3.unsat:
            return "sat", (insns, cand_bias_bv16, iters, cexs)
        if vres != z3.sat:
            return "unknown", None
        cex_val = s_ver.model().eval(x_sym, model_completion=True).as_long()
        if cex_val in examples:
            return "unknown", None
        examples.append(cex_val)
        cexs.append(cex_val)


def _synthesize_fixed_length(
    target: CegisTarget,
    length: int,
    timeout_ms: int = 15000,
    demanded_pre_ops: list[SynthInsn] | None = None,
) -> tuple[str, tuple[list[SynthInsn], int | None, int, list[int]] | None]:
    """
    Attempt CEGIS synthesis at exact instruction count `length` using pure QF_BV partitions:
    (1) multiplier-free over full bitwise/add ops,
    (2) `OP_MUL_IMM` at slot 0 (`x * imm0`),
    (3) when `length >= 2`, concrete demanded-bit pre-op at slot 0 + linear `OP_MUL_IMM` at slot 1.
    Returns `("unsat", None)` ONLY when every searched partition is proven UNSAT.
    """
    non_mul = tuple(c for c in target.allowed_ops if c != OP_MUL_IMM)
    all_unsat = True

    if non_mul:
        st, pay = _cegis_loop_partition(target, length, [non_mul] * length, timeout_ms)
        if st == "sat":
            return "sat", pay
        if st != "unsat":
            all_unsat = False

    if OP_MUL_IMM in target.allowed_ops:
        st0, pay0 = _cegis_loop_partition(
            target,
            length,
            [(OP_MUL_IMM,)] + [non_mul if non_mul else (OP_MUL_IMM,)] * (length - 1),
            timeout_ms,
        )
        if st0 == "sat":
            return "sat", pay0
        if st0 != "unsat":
            all_unsat = False

        if length >= 2:
            pre_ops = demanded_pre_ops
            if pre_ops is None:
                _, pre_ops = _compute_demanded_input_mask(target)
            tail = [non_mul if non_mul else (OP_MUL_IMM,)] * (length - 2)
            for pre_op in pre_ops:
                slots = [(pre_op.op,), (OP_MUL_IMM,)] + tail
                st_p, pay_p = _cegis_loop_partition(target, length, slots, timeout_ms, fixed_slot0=pre_op)
                if st_p == "sat":
                    return "sat", pay_p
                if st_p != "unsat":
                    all_unsat = False

    return ("unsat" if all_unsat else "unknown"), None


def _spec_q8_0_pair(x: z3.BitVecRef, scaled: bool) -> z3.BitVecRef:
    b0 = z3.Extract(7, 0, x)
    b1 = z3.Extract(15, 8, x)
    exp = 0x48 if scaled else 0x64
    lo = z3.Concat(z3.BitVecVal(exp, 8), b0 ^ z3.BitVecVal(0x80, 8))
    hi = z3.Concat(z3.BitVecVal(exp, 8), b1 ^ z3.BitVecVal(0x80, 8))
    return z3.Concat(hi, lo)


def _spec_q4_k_hi_nibble_fp16(w: z3.BitVecRef) -> tuple[z3.FPRef, z3.FPRef]:
    n_lo = z3.ZeroExt(28, z3.Extract(7, 4, w))
    n_hi = z3.ZeroExt(28, z3.Extract(23, 20, w))
    return (
        z3.fpUnsignedToFP(fsmt.rne(), n_lo, z3.Float16()),
        z3.fpUnsignedToFP(fsmt.rne(), n_hi, z3.Float16()),
    )


def _spec_q4_k_mm_q23(qw: z3.BitVecRef) -> z3.BitVecRef:
    b2 = z3.Extract(23, 16, qw)
    b3 = z3.Extract(31, 24, qw)
    lo = z3.Concat(z3.BitVecVal(0x64, 8), b2)
    hi = z3.Concat(z3.BitVecVal(0x64, 8), b3)
    return z3.Concat(hi, lo)


def _spec_q5_0_qh_scatter(qh: z3.BitVecRef) -> z3.BitVecRef:
    b0 = (qh & 1) << 4
    b1 = (qh & 2) << 11
    b2 = (qh & 4) << 18
    b3 = (qh & 8) << 25
    return b0 | b1 | b2 | b3


def _spec_q1_0_sign_pair(bits: z3.BitVecRef) -> z3.BitVecRef:
    lo = z3.If((bits & 1) != 0, z3.BitVecVal(0x3C00, 16), z3.BitVecVal(0xBC00, 16))
    hi = z3.If((bits & 2) != 0, z3.BitVecVal(0x3C00, 16), z3.BitVecVal(0xBC00, 16))
    return z3.Concat(hi, lo)


def build_cegis_targets() -> list[CegisTarget]:
    return [
        CegisTarget(
            name="q8_0_matvec_unpack",
            description="16-bit Q8_0 byte pair -> f16vec2 (/128) packed word before +(-9.0)",
            shader_ref="mul_mat_vec.comp:101-108",
            cost_model="bitwise_only",
            allowed_ops=BITWISE_OPS,
            max_len=5,
            fp16_bias=None,
            synth_bias=False,
            input_mask=0xFFFF,
            seed_examples=[0x0000, 0x0080, 0x8000, 0x7F80, 0xFF01, 0x1234],
            baseline_glsl_expr="((((x ^ 0x8080u) & 0x00FFu) | (((x ^ 0x8080u) & 0xFF00u) << 8u)) | 0x48004800u)",
            baseline_bias_expr="f16vec2(-9.0)",
            z3_precond=lambda x: z3.Extract(31, 16, x) == 0,
            z3_spec=lambda x: _spec_q8_0_pair(x, scaled=True),
        ),
        CegisTarget(
            name="q8_0_mm_unpack",
            description="16-bit Q8_0 byte pair -> f16vec2 unscaled packed word before +(-1152.0)",
            shader_ref="mul_mm_funcs.glsl:475-478",
            cost_model="bitwise_only",
            allowed_ops=BITWISE_OPS,
            max_len=5,
            fp16_bias=None,
            synth_bias=False,
            input_mask=0xFFFF,
            seed_examples=[0x0000, 0x0080, 0x8000, 0x7F80, 0xFF01, 0xABCD],
            baseline_glsl_expr="((((x ^ 0x8080u) & 0x00FFu) | (((x ^ 0x8080u) & 0xFF00u) << 8u)) | 0x64006400u)",
            baseline_bias_expr="f16vec2(-1152.0)",
            z3_precond=lambda x: z3.Extract(31, 16, x) == 0,
            z3_spec=lambda x: _spec_q8_0_pair(x, scaled=False),
        ),
        CegisTarget(
            name="q4_k_hi_nibble_fp16",
            description="32-bit high-nibble pair -> IEEE-754 f16vec2 vs naive shift baseline (re-discovers 9-op production parity)",
            shader_ref="mul_mat_vec_q4_k.comp:69",
            cost_model="bitwise_only",
            allowed_ops=BITWISE_OPS,
            max_len=3,
            fp16_bias=None,
            synth_bias=True,
            input_mask=0xFFFFFFFF,
            seed_examples=[0x00000000, 0x00F000F0, 0x00100020, 0xFFF0FFF0, 0x12345678, 0x00A00050],
            baseline_glsl_expr="(((x >> 4u) & 0x000F000Fu) | 0x64006400u)",
            baseline_bias_expr="f16vec2(-1024.0)",
            z3_precond=lambda x: z3.BoolVal(True),
            z3_spec=_spec_q4_k_hi_nibble_fp16,
        ),
        CegisTarget(
            name="q4_k_mm_q23_pair",
            description="Pre-masked Q4_K/Q5_K/Q6_K bytes (2,3) <= 0x3F -> contiguous f16vec2 packed word",
            shader_ref="mul_mm_funcs.glsl:626,671",
            cost_model="spirv_alu",
            allowed_ops=ALL_ALU_OPS,
            max_len=5,
            fp16_bias=None,
            synth_bias=False,
            input_mask=0x3F3F3F3F,
            seed_examples=[0x00000000, 0x01020304, 0x3F003F00, 0x003F003F, 0x152A0000, 0x22113300],
            baseline_glsl_expr="((((x >> 16u) & 0x00FFu) | ((x >> 8u) & 0xFF0000u)) | 0x64006400u)",
            baseline_bias_expr="f16vec2(-1024.0)",
            z3_precond=lambda x: (x & z3.BitVecVal(0xC0C0C0C0, 32)) == 0,
            z3_spec=_spec_q4_k_mm_q23,
        ),
        CegisTarget(
            name="q5_0_qh_scatter",
            description="4-bit qh -> sparse bits {4,12,20,28} vs naive shift-or reference (re-discovers 8-op production magic mul parity)",
            shader_ref="mul_mat_vecq_funcs.glsl:94",
            cost_model="spirv_alu",
            allowed_ops=ALL_ALU_OPS,
            max_len=4,
            fp16_bias=None,
            synth_bias=False,
            input_mask=0xFFFFFFFF,
            seed_examples=[0, 1, 2, 4, 8, 5, 10, 15, 0xFFFFFFF0],
            baseline_glsl_expr="(((x & 1u) << 4u) | ((x & 2u) << 11u) | ((x & 4u) << 18u) | ((x & 8u) << 25u))",
            baseline_bias_expr=None,
            z3_precond=lambda x: z3.BoolVal(True),
            z3_spec=_spec_q5_0_qh_scatter,
        ),
        CegisTarget(
            name="q1_0_sign_pair_branchless",
            description="2-bit Q1_0 weight pair -> branchless f16vec2(+/-1.0, +/-1.0) IEEE-754 encoding",
            shader_ref="mul_mm_funcs.glsl:502-523",
            cost_model="spirv_alu",
            allowed_ops=ALL_ALU_OPS,
            max_len=5,
            fp16_bias=None,
            synth_bias=False,
            input_mask=0xFFFFFFFF,
            seed_examples=[0, 1, 2, 3, 4, 0xFFFC, 0xFFFFFFFF],
            baseline_glsl_expr="packHalf2x16(vec2((x & 1u) != 0u ? 1.0 : -1.0, (x & 2u) != 0u ? 1.0 : -1.0))",
            baseline_bias_expr=None,
            z3_precond=lambda x: z3.BoolVal(True),
            z3_spec=_spec_q1_0_sign_pair,
        ),
    ]


def run_cegis_synthesis(target_names: list[str] | None = None, timeout_ms: int = 15000) -> list[CegisResult]:
    targets = build_cegis_targets()
    if target_names is not None:
        targets = [t for t in targets if t.name in target_names]

    results: list[CegisResult] = []
    for t in targets:
        t0 = time.monotonic()
        scope = "linear_mul_grammar" if OP_MUL_IMM in t.allowed_ops else "complete_bitwise"
        demanded_pre_ops: list[SynthInsn] = []
        if OP_MUL_IMM in t.allowed_ops:
            _, demanded_pre_ops = _compute_demanded_input_mask(t)

        min_unsat = 0
        prefix_all_unsat = True
        found: tuple[list[SynthInsn], int | None, int, list[int]] | None = None
        for L in range(1, t.max_len + 1):
            st_l, attempt = _synthesize_fixed_length(
                t,
                L,
                timeout_ms=timeout_ms,
                demanded_pre_ops=demanded_pre_ops,
            )
            if st_l == "unsat":
                if prefix_all_unsat:
                    min_unsat = L
            else:
                prefix_all_unsat = False
                if st_l == "sat" and attempt is not None:
                    found = attempt
                    break

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        if found is None:
            results.append(CegisResult(
                name=t.name,
                description=t.description,
                shader_ref=t.shader_ref,
                cost_model=t.cost_model,
                proven=False,
                minimal_unsat_len=min_unsat,
                synthesized_len=-1,
                instructions=[],
                glsl_expr="",
                bias_fp16=None,
                bias_bv16=None,
                baseline_glsl_expr=t.baseline_glsl_expr,
                baseline_bias_expr=t.baseline_bias_expr,
                cegis_iters=0,
                counterexamples=[],
                synth_elapsed_ms=elapsed_ms,
                minimality_scope=scope,
            ))
            continue

        insns, bias_bv16, iters, cexs = found
        bias_fp16 = float(struct.unpack("<e", struct.pack("<H", bias_bv16))[0]) if bias_bv16 is not None else t.fp16_bias
        results.append(CegisResult(
            name=t.name,
            description=t.description,
            shader_ref=t.shader_ref,
            cost_model=t.cost_model,
            proven=True,
            minimal_unsat_len=min_unsat,
            synthesized_len=len(insns),
            instructions=insns,
            glsl_expr=_prog_to_glsl(insns, "x"),
            bias_fp16=bias_fp16,
            bias_bv16=bias_bv16,
            baseline_glsl_expr=t.baseline_glsl_expr,
            baseline_bias_expr=t.baseline_bias_expr,
            cegis_iters=iters,
            counterexamples=cexs,
            synth_elapsed_ms=elapsed_ms,
            minimality_scope=scope,
        ))
    return results


def _emit_glsl_kernel(expr: str, bias_expr: str | None, output_is_fp16vec2: bool) -> str:
    if output_is_fp16vec2:
        b_add = f" + {bias_expr}" if bias_expr else ""
        return f"""#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(binding = 0) readonly  buffer InBuf  {{ uint     in_vals[]; }};
layout(binding = 1) writeonly buffer OutBuf {{ f16vec2  out_vals[]; }};
void main() {{
    uint x = in_vals[0];
    uint packed = {expr};
    out_vals[0] = unpackFloat2x16(packed){b_add};
}}
"""
    return f"""#version 450
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(binding = 0) readonly  buffer InBuf  {{ uint in_vals[]; }};
layout(binding = 1) writeonly buffer OutBuf {{ uint out_vals[]; }};
void main() {{
    uint x = in_vals[0];
    out_vals[0] = {expr};
}}
"""


def compile_cegis_closed_loop(results: list[CegisResult]) -> dict[str, tuple[bytes, bytes]]:
    """
    Emit standalone GLSL compute shaders for BOTH baseline and synthesized
    candidates, compile with `glslc -O` + `spirv-val`, and return `{name: (base_spv, cand_spv)}`.
    Works cleanly without `z3` installed locally.
    """
    spv_pairs: dict[str, tuple[bytes, bytes]] = {}
    for r in results:
        if not r.proven:
            continue
        is_fp16_out = (r.baseline_bias_expr is not None) or (r.bias_fp16 is not None)
        if r.name == "q1_0_sign_pair_branchless":
            base_src = _emit_glsl_kernel(r.baseline_glsl_expr, None, False)
            cand_src = _emit_glsl_kernel(r.glsl_expr, None, False)
        else:
            cand_bias = f"f16vec2({r.bias_fp16})" if r.bias_fp16 is not None else r.baseline_bias_expr
            base_src = _emit_glsl_kernel(r.baseline_glsl_expr, r.baseline_bias_expr, is_fp16_out)
            cand_src = _emit_glsl_kernel(r.glsl_expr, cand_bias, is_fp16_out)

        base_cs: CompiledShader = compile_glsl_source(base_src, name=f"cegis_{r.name}_base", include_dir=None, optimize=True)
        cand_cs: CompiledShader = compile_glsl_source(cand_src, name=f"cegis_{r.name}_cand", include_dir=None, optimize=True)
        spv_pairs[r.name] = (base_cs.spv_bytes, cand_cs.spv_bytes)
    return spv_pairs


def verify_cegis_closed_loop(results: list[CegisResult], spv_pairs: dict[str, tuple[bytes, bytes]]) -> None:
    """
    Lift BOTH real compiled `.spv` binaries (`base_spv`, `cand_spv`) via `SpvSymbolicLifter`,
    prove bit-exact SSBO output equivalence (`lifted_cand == lifted_base == spec`) in Z3,
    and populate exact compiled SPIR-V ALU counts (`spv_baseline_ops` vs `spv_cand_ops`).
    """
    targets = {t.name: t for t in build_cegis_targets()}
    mem_in = z3.Array("mem_b0", z3.BitVecSort(32), z3.BitVecSort(8))
    x_word = z3.Concat(
        z3.Select(mem_in, z3.BitVecVal(3, 32)),
        z3.Select(mem_in, z3.BitVecVal(2, 32)),
        z3.Select(mem_in, z3.BitVecVal(1, 32)),
        z3.Select(mem_in, z3.BitVecVal(0, 32)),
    )

    for r in results:
        if not r.proven or r.name not in spv_pairs:
            continue
        t = targets[r.name]
        base_bytes, cand_bytes = spv_pairs[r.name]
        base_mod = parse_spirv_bytes(base_bytes)
        cand_mod = parse_spirv_bytes(cand_bytes)
        r.spv_baseline_ops = count_spirv_alu_stats(base_mod)
        r.spv_cand_ops = count_spirv_alu_stats(cand_mod)

        env = SymbolicEnv(workgroup_id=(0, 0, 0), local_invocation_id=(0, 0, 0), symbolic_bindings={0: mem_in})
        tr_base = SpvSymbolicLifter(base_mod, {}, env).lift_entry()
        tr_cand = SpvSymbolicLifter(cand_mod, {}, env).lift_entry()
        st_base = tr_base.ssbo_stores(1)
        st_cand = tr_cand.ssbo_stores(1)
        if len(st_base) != 1 or len(st_cand) != 1:
            r.spv_verified = False
            r.spv_details = f"Unexpected SSBO store count: base={len(st_base)}, cand={len(st_cand)}"
            continue

        val_base = st_base[0].value
        val_cand = st_cand[0].value
        precond = t.z3_precond(x_word)
        s = z3.Solver()
        s.set("timeout", 15000)
        s.add(precond)
        spec_val = t.z3_spec(x_word)
        if isinstance(val_base, tuple):
            # Independent end-to-end FP16 spec (not relying solely on baseline expression)
            if t.name in ("q8_0_matvec_unpack", "q8_0_mm_unpack", "q4_k_mm_q23_pair"):
                s_lo, s_hi = fsmt.unpack_float2x16(spec_val)
                bias_map = {
                    "q8_0_matvec_unpack": -9.0,
                    "q8_0_mm_unpack": -1152.0,
                    "q4_k_mm_q23_pair": -1024.0,
                }
                bf = fsmt.fp16_from_float(bias_map[t.name])
                spec_fp_pair = (s_lo + bf, s_hi + bf)
            else:
                spec_fp_pair = spec_val
            s.add(z3.Or(
                fsmt.fp16_to_bv16(val_base[0]) != fsmt.fp16_to_bv16(val_cand[0]),
                fsmt.fp16_to_bv16(val_base[1]) != fsmt.fp16_to_bv16(val_cand[1]),
                fsmt.fp16_to_bv16(spec_fp_pair[0]) != fsmt.fp16_to_bv16(val_cand[0]),
                fsmt.fp16_to_bv16(spec_fp_pair[1]) != fsmt.fp16_to_bv16(val_cand[1]),
                z3.fpIsNaN(val_cand[0]),
                z3.fpIsInf(val_cand[0]),
                z3.fpIsNaN(val_cand[1]),
                z3.fpIsInf(val_cand[1]),
            ))
        else:
            s.add(z3.Or(val_base != val_cand, val_cand != spec_val))

        chk = s.check()
        if chk == z3.unsat:
            b_ops = r.spv_baseline_ops["total_exec_ops"]
            c_ops = r.spv_cand_ops["total_exec_ops"]
            delta = c_ops - b_ops
            pct = (100.0 * delta / b_ops) if b_ops > 0 else 0.0
            r.spv_verified = True
            suffix = "; naive baseline (matches production parity)" if t.name in ("q4_k_hi_nibble_fp16", "q5_0_qh_scatter") else ""
            r.spv_details = f"Lifted compiled SPIR-V bit-exact (vs baseline & z3_spec) & 0 NaN/Inf; SPIR-V exec_ops: {b_ops} -> {c_ops} ({delta:+d} ops, {pct:+.1f}%){suffix}"
        else:
            r.spv_verified = False
            r.spv_details = f"Closed-loop SPIR-V mismatch: {chk}"

"""
Compiled-SPIR-V SSA + Memory Lifter to Z3 SMT.

Executes parsed `SpvModule` binaries directly (either an entry point like `main`
or helper functions such as `load_a_to_shmem` / `dot_planes` / `calc_superblock`),
tracking:
  - Unified byte-addressable StorageBuffer memories per descriptor binding
  - Workgroup shared-memory arrays with bounds-check logging and symbolic reads
  - Exact Z3 BitVec arithmetic (using LShR/UDiv/URem/ULT for unsigned ops)
  - IEEE-754 Z3 Float16 / Float32 semantics (or lightweight symbolic algebra)
  - Structured CFG execution with spec-constant pruning, phi merging, and bounded loops
"""

from __future__ import annotations

import copy
import struct
from dataclasses import dataclass, field
from typing import Any

import z3

from . import fp16_smt as fsmt
from .spv_constants import BuiltIn, GLSLstd450, Op, StorageClass
from .spv_parser import SpvFunction, SpvInstruction, SpvModule, SpvType


def _is_z3(v: Any) -> bool:
    return isinstance(v, z3.AstRef)


def _as_bv(v: Any, width: int = 32) -> z3.BitVecRef:
    if isinstance(v, z3.BitVecRef):
        if v.size() == width:
            return v
        if v.size() < width:
            return z3.ZeroExt(width - v.size(), v)
        return z3.Extract(width - 1, 0, v)
    if isinstance(v, z3.BoolRef):
        return z3.If(v, z3.BitVecVal(1, width), z3.BitVecVal(0, width))
    if isinstance(v, bool):
        return z3.BitVecVal(1 if v else 0, width)
    if isinstance(v, int):
        return z3.BitVecVal(v & ((1 << width) - 1), width)
    raise TypeError(f"Cannot convert {type(v).__name__} ({v!r}) to BitVec({width})")


def _as_sbv(v: Any, width: int = 32) -> z3.BitVecRef:
    if isinstance(v, z3.BitVecRef):
        if v.size() == width:
            return v
        if v.size() < width:
            return z3.SignExt(width - v.size(), v)
        return z3.Extract(width - 1, 0, v)
    return _as_bv(v, width)


def _as_bool(v: Any) -> z3.BoolRef:
    if isinstance(v, z3.BoolRef):
        return v
    if isinstance(v, bool):
        return z3.BoolVal(v)
    if isinstance(v, int):
        return z3.BoolVal(v != 0)
    if isinstance(v, z3.BitVecRef):
        return v != 0
    raise TypeError(f"Cannot convert {type(v).__name__} to Bool")


def _try_concrete_int(v: Any) -> int | None:
    if isinstance(v, bool):
        return 1 if v else 0
    if isinstance(v, int):
        return v
    if isinstance(v, z3.BitVecNumRef):
        return v.as_long()
    if isinstance(v, z3.BitVecRef):
        s = z3.simplify(v)
        if isinstance(s, z3.BitVecNumRef):
            return s.as_long()
    return None


def _try_concrete_bool(v: Any) -> bool | None:
    if isinstance(v, bool):
        return v
    if isinstance(v, z3.BoolRef):
        s = z3.simplify(v)
        if z3.is_true(s):
            return True
        if z3.is_false(s):
            return False
    return None


def _ite_merge(cond: z3.BoolRef, a: Any, b: Any) -> Any:
    if a is b:
        return a
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        res = [_ite_merge(cond, x, y) for x, y in zip(a, b)]
        return tuple(res) if isinstance(a, tuple) else res
    if isinstance(a, dict) and isinstance(b, dict):
        keys = set(a.keys()) | set(b.keys())
        return {k: _ite_merge(cond, a.get(k), b.get(k)) for k in keys if k in a and k in b}
    if a is None or b is None:
        return a if b is None else b
    if isinstance(a, bool) and isinstance(b, bool):
        return z3.BoolVal(a) if a == b else z3.If(cond, z3.BoolVal(a), z3.BoolVal(b))
    if isinstance(a, int) and isinstance(b, int):
        return a if a == b else z3.If(cond, z3.BitVecVal(a, 32), z3.BitVecVal(b, 32))
    if isinstance(a, float) and isinstance(b, float):
        if a == b:
            return a
        return z3.If(cond, fsmt.fp32_from_float(a), fsmt.fp32_from_float(b))
    if _is_z3(a) or _is_z3(b):
        if isinstance(a, z3.BoolRef) or isinstance(b, z3.BoolRef):
            return z3.If(cond, _as_bool(a), _as_bool(b))
        if isinstance(a, z3.BitVecRef) or isinstance(b, z3.BitVecRef):
            w = a.size() if isinstance(a, z3.BitVecRef) else b.size()
            return z3.If(cond, _as_bv(a, w), _as_bv(b, w))
        if isinstance(a, z3.FPRef) or isinstance(b, z3.FPRef):
            sort = a.sort() if isinstance(a, z3.FPRef) else b.sort()
            fa = a if isinstance(a, z3.FPRef) else (fsmt.fp16_from_float(a) if sort == z3.Float16() else fsmt.fp32_from_float(a))
            fb = b if isinstance(b, z3.FPRef) else (fsmt.fp16_from_float(b) if sort == z3.Float16() else fsmt.fp32_from_float(b))
            return z3.If(cond, fa, fb)
        if isinstance(a, z3.ArrayRef) and isinstance(b, z3.ArrayRef):
            return z3.If(cond, a, b)
    if a == b:
        return a
    return a


@dataclass(frozen=True)
class PointerRef:
    storage_class: int
    var_id: int
    var_name: str
    pointee_type_id: int
    binding: int | None = None
    byte_offset: Any = 0
    index_path: tuple[Any, ...] = ()


@dataclass(frozen=True)
class MemAccess:
    kind: str  # "load" | "store"
    storage_class: str  # "StorageBuffer" | "Workgroup"
    var_name: str
    binding: int | None
    byte_offset: Any
    elem_bytes: int
    indices: tuple[Any, ...]
    array_dims: tuple[int, ...]
    value: Any
    path_cond: z3.BoolRef
    word_offset: int
    ssa_id: int | None
    write_id: int = -1
    barrier_epoch: int = 0


@dataclass(frozen=True)
class BitcastEvent:
    word_offset: int
    ssa_id: int
    src_bv32: Any
    dst_type_desc: str
    result_val: Any
    path_cond: z3.BoolRef


@dataclass(frozen=True)
class FloatOpEvent:
    op: str  # "FAdd" | "FSub" | "FMul" | "Fma" | "FConvert"
    word_offset: int
    ssa_id: int
    width: int
    args: tuple[Any, ...]
    result_val: Any
    path_cond: z3.BoolRef


@dataclass(frozen=True)
class IntToFloatEvent:
    signed: bool
    word_offset: int
    ssa_id: int
    int_val: Any
    result_val: Any
    path_cond: z3.BoolRef


@dataclass(frozen=True)
class CoopMatEvent:
    kind: str  # "load" | "store" | "mul_add"
    var_name: str
    storage_class: str
    base_offset: Any
    stride: Any
    layout: int
    rows: int
    cols: int
    elem_bytes: int
    array_len_elems: int | None
    path_cond: z3.BoolRef
    word_offset: int


@dataclass
class SymbolicEnv:
    """Execution environment configuration for lifting a compiled SPIR-V module."""

    push_constants: dict[Any, Any] = field(default_factory=dict)
    pc_fields: tuple[str, ...] = ()
    builtins: dict[int, Any] = field(default_factory=dict)
    subgroup_size: Any = 32
    num_subgroups: Any = 1
    subgroup_id: Any = 0
    subgroup_local_invocation_id: Any = 0
    workgroup_id: tuple[Any, Any, Any] = (0, 0, 0)
    local_invocation_id: tuple[Any, Any, Any] = (0, 0, 0)
    num_workgroups: tuple[Any, Any, Any] = (1, 1, 1)
    max_dynamic_iters: int = 1
    max_unroll_iters: int = 512
    fp32_as_z3: bool = True
    symbolic_bindings: dict[int, z3.ArrayRef] = field(default_factory=dict)
    env_constraints: list[z3.BoolRef] = field(default_factory=list)
    subgroup_fmax_overrides: dict[int, Any] = field(default_factory=dict)
    subgroup_iadd_overrides: dict[int, Any] = field(default_factory=dict)
    subgroup_ballot_overrides: dict[int, Any] = field(default_factory=dict)
    subgroup_shuffle_xor_overrides: dict[int | tuple[int, int], Any] = field(default_factory=dict)
    wg_barrier_mem_overrides: dict[int, dict[tuple[str, tuple[int, ...]], Any]] = field(default_factory=dict)

    def builtin_value(self, builtin_code: int, local_size: tuple[int, int, int]) -> Any:
        if builtin_code in self.builtins:
            return self.builtins[builtin_code]
        if builtin_code == BuiltIn.WorkgroupSize:
            return local_size
        if builtin_code == BuiltIn.WorkgroupId:
            return self.workgroup_id
        if builtin_code == BuiltIn.LocalInvocationId:
            return self.local_invocation_id
        if builtin_code == BuiltIn.GlobalInvocationId:
            return tuple(
                _as_bv(self.workgroup_id[i], 32) * _as_bv(local_size[i], 32) + _as_bv(self.local_invocation_id[i], 32)
                for i in range(3)
            )
        if builtin_code == BuiltIn.NumWorkgroups:
            return self.num_workgroups
        if builtin_code == BuiltIn.SubgroupSize:
            return self.subgroup_size
        if builtin_code == BuiltIn.NumSubgroups:
            return self.num_subgroups
        if builtin_code == BuiltIn.SubgroupId:
            return self.subgroup_id
        if builtin_code == BuiltIn.SubgroupLocalInvocationId:
            return self.subgroup_local_invocation_id
        if builtin_code == BuiltIn.LocalInvocationIndex:
            return self.local_invocation_id[0]
        raise KeyError(f"Unsupported BuiltIn {builtin_code}")


@dataclass
class ExecState:
    ssa: dict[int, Any]
    local_mem: dict[int, Any]
    wg_mem: dict[int, dict[tuple[int, ...], Any]]
    wg_sym_arrays: dict[int, z3.ArrayRef]
    binding_writes: dict[int, list[MemAccess]]
    path_cond: z3.BoolRef
    barrier_epoch: int = 0
    shuffle_xor_occ: dict[int, int] = field(default_factory=dict)

    def clone(self, new_cond: z3.BoolRef | None = None) -> "ExecState":
        return ExecState(
            ssa=dict(self.ssa),
            local_mem=copy.deepcopy(self.local_mem),
            wg_mem={k: dict(v) for k, v in self.wg_mem.items()},
            wg_sym_arrays=dict(self.wg_sym_arrays),
            binding_writes={k: list(v) for k, v in self.binding_writes.items()},
            path_cond=self.path_cond if new_cond is None else new_cond,
            barrier_epoch=self.barrier_epoch,
            shuffle_xor_occ=dict(self.shuffle_xor_occ),
        )


@dataclass
class LiftTrace:
    module: SpvModule
    spec_values: dict[int, int]
    const_env: dict[int, Any]
    mem_accesses: list[MemAccess] = field(default_factory=list)
    wg_accesses: list[MemAccess] = field(default_factory=list)
    bitcasts: list[BitcastEvent] = field(default_factory=list)
    float_ops: list[FloatOpEvent] = field(default_factory=list)
    i2f_ops: list[IntToFloatEvent] = field(default_factory=list)
    coopmat_events: list[CoopMatEvent] = field(default_factory=list)
    subgroup_events: list[tuple[str, Any, z3.BoolRef]] = field(default_factory=list)
    barrier_events: list[tuple[int, int]] = field(default_factory=list)
    loop_truncated: list[tuple[int, int, str]] = field(default_factory=list)
    final_states: list[tuple[ExecState, Any]] = field(default_factory=list)

    def ssbo_stores(self, binding: int) -> list[MemAccess]:
        out: list[MemAccess] = []
        for st, _ in self.final_states:
            out.extend(st.binding_writes.get(binding, []))
        if not out:
            out = [m for m in self.mem_accesses if m.kind == "store" and m.binding == binding]
        return out

    def ssbo_loads(self, binding: int) -> list[MemAccess]:
        return [m for m in self.mem_accesses if m.kind == "load" and m.binding == binding]


class SpvSymbolicLifter:
    """Symbolic executor / SMT lifter over compiled SPIR-V `SpvModule`s."""

    def __init__(self, module: SpvModule, spec_values: dict[int, int] | None = None, env: SymbolicEnv | None = None):
        self.mod = module
        self.spec_values = spec_values or {}
        self.env = env or SymbolicEnv()
        self.const_env = self.mod.specialize(self.spec_values)
        self.binding_arrays: dict[int, z3.ArrayRef] = {}
        self.push_const_cache: dict[tuple[int, int], Any] = {}
        self.trace = LiftTrace(module=self.mod, spec_values=self.spec_values, const_env=self.const_env)
        self._local_size = self._resolve_local_size()
        self._next_write_id = 0

    def _resolve_local_size(self) -> tuple[int, int, int]:
        for vid, v in self.mod.global_vars.items():
            if self.mod.get_builtin(vid) == BuiltIn.WorkgroupSize and vid in self.const_env:
                val = self.const_env[vid]
                if isinstance(val, tuple) and len(val) == 3:
                    return (int(val[0]), int(val[1]), int(val[2]))
        for cid, c in self.mod.constants.items():
            if self.mod.get_builtin(cid) == BuiltIn.WorkgroupSize and cid in self.const_env:
                val = self.const_env[cid]
                if isinstance(val, tuple) and len(val) == 3:
                    return (int(val[0]), int(val[1]), int(val[2]))
        return self.mod.local_size

    def _binding_mem(self, binding: int) -> z3.ArrayRef:
        if binding in self.env.symbolic_bindings:
            return self.env.symbolic_bindings[binding]
        if binding not in self.binding_arrays:
            self.binding_arrays[binding] = z3.Array(f"mem_b{binding}", z3.BitVecSort(32), z3.BitVecSort(8))
        return self.binding_arrays[binding]

    def _const_to_runtime(self, cid: int) -> Any:
        val = self.const_env[cid]
        c = self.mod.constants[cid]
        return self._python_const_to_val(c.type_id, val)

    def _coopmat_len(self, ty: Any) -> int:
        rows = int(self.const_env[ty.rows_id])
        cols = int(self.const_env[ty.cols_id])
        warp = _try_concrete_int(self.env.subgroup_size) or 32
        return max(1, (rows * cols) // warp)

    def _python_const_to_val(self, type_id: int, val: Any) -> Any:
        ty = self.mod.types[type_id]
        if ty.kind == "float":
            if ty.width == 16:
                return fsmt.fp16_from_float(float(val))
            return fsmt.fp32_from_float(float(val))
        if ty.kind == "vector":
            return tuple(self._python_const_to_val(ty.elem_type, x) for x in val)
        if ty.kind == "array":
            return [self._python_const_to_val(ty.elem_type, x) for x in val]
        if ty.kind == "struct":
            return [self._python_const_to_val(mt, x) for mt, x in zip(ty.member_types, val)]
        if ty.kind == "coopmat":
            n_elems = self._coopmat_len(ty)
            if isinstance(val, (list, tuple)) and len(val) == 1:
                v0 = self._python_const_to_val(ty.elem_type, val[0])
                return [v0 for _ in range(n_elems)]
            if isinstance(val, (list, tuple)) and len(val) == n_elems:
                return [self._python_const_to_val(ty.elem_type, x) for x in val]
            return [self._default_val_for_type(ty.elem_type) for _ in range(n_elems)]
        return val

    def _default_val_for_type(self, type_id: int) -> Any:
        ty = self.mod.types[type_id]
        if ty.kind == "bool":
            return False
        if ty.kind == "int":
            return 0
        if ty.kind == "float":
            return fsmt.fp16_from_float(0.0) if ty.width == 16 else fsmt.fp32_from_float(0.0)
        if ty.kind == "vector":
            return tuple(self._default_val_for_type(ty.elem_type) for _ in range(ty.count))
        if ty.kind == "matrix":
            return tuple(self._default_val_for_type(ty.elem_type) for _ in range(ty.count))
        if ty.kind == "array":
            length = int(self.const_env[ty.length_id])
            return [self._default_val_for_type(ty.elem_type) for _ in range(length)]
        if ty.kind == "struct":
            return [self._default_val_for_type(mt) for mt in ty.member_types]
        if ty.kind == "coopmat":
            return [self._default_val_for_type(ty.elem_type) for _ in range(self._coopmat_len(ty))]
        return 0

    def _init_exec_state(self) -> ExecState:
        ssa: dict[int, Any] = {}
        for cid in self.mod.constants:
            ssa[cid] = self._const_to_runtime(cid)

        wg_mem: dict[int, dict[tuple[int, ...], Any]] = {}
        wg_sym_arrays: dict[int, z3.ArrayRef] = {}
        local_mem: dict[int, Any] = {}

        for vid, v in self.mod.global_vars.items():
            vname = self.mod.names.get(vid, f"g_{vid}")
            ssa[vid] = PointerRef(
                storage_class=v.storage_class,
                var_id=vid,
                var_name=vname,
                pointee_type_id=v.pointee_type_id,
                binding=self.mod.get_binding(vid),
                byte_offset=0,
                index_path=(),
            )
            if v.storage_class == StorageClass.Workgroup:
                wg_mem[vid] = {}
                elem_tid, _dims = self._wg_leaf_type_and_dims(v.pointee_type_id)
                ebits = max(8, self.mod.type_byte_size(elem_tid, self.const_env) * 8)
                wg_sym_arrays[vid] = z3.Array(f"wg_{vname}_{vid}", z3.BitVecSort(32), z3.BitVecSort(ebits))
            elif v.storage_class == StorageClass.Private and v.initializer_id is not None:
                local_mem[vid] = self._const_to_runtime(v.initializer_id)

        return ExecState(
            ssa=ssa,
            local_mem=local_mem,
            wg_mem=wg_mem,
            wg_sym_arrays=wg_sym_arrays,
            binding_writes={},
            path_cond=z3.BoolVal(True),
        )

    def lift_entry(self, entry_name: str = "main") -> LiftTrace:
        fn = self.mod.entry_function(entry_name)
        state = self._init_exec_state()
        outcomes = self._call_function(fn, [], state)
        self.trace.final_states = outcomes
        return self.trace

    def lift_function(self, func_name_prefix: str, args: list[Any], exact: bool = False) -> LiftTrace:
        fn = self.mod.find_function_by_name(func_name_prefix, exact=exact)
        if fn is None:
            raise KeyError(f"Function starting with {func_name_prefix!r} not found")
        state = self._init_exec_state()
        outcomes = self._call_function(fn, args, state)
        self.trace.final_states = outcomes
        return self.trace

    def _init_func_locals(self, fn: SpvFunction, state: ExecState) -> None:
        for lv in fn.local_vars:
            vname = self.mod.names.get(lv.var_id, f"loc_{lv.var_id}")
            state.ssa[lv.var_id] = PointerRef(
                storage_class=StorageClass.Function,
                var_id=lv.var_id,
                var_name=vname,
                pointee_type_id=lv.pointee_type_id,
                index_path=(),
            )
            if lv.initializer_id is not None:
                state.local_mem[lv.var_id] = self._const_to_runtime(lv.initializer_id)
            else:
                state.local_mem[lv.var_id] = self._default_val_for_type(lv.pointee_type_id)

    def _call_function(self, fn: SpvFunction, args: list[Any], state: ExecState) -> list[tuple[ExecState, Any]]:
        saved_ssa = dict(state.ssa)
        saved_locals = copy.deepcopy(state.local_mem)
        for (pid, pty_id), arg in zip(fn.params, args):
            pty = self.mod.types[pty_id]
            if pty.kind == "pointer" and pty.storage_class == StorageClass.Function and not isinstance(arg, PointerRef):
                syn_id = -abs(pid) - 100000
                state.local_mem[syn_id] = arg
                state.ssa[pid] = PointerRef(
                    storage_class=StorageClass.Function,
                    var_id=syn_id,
                    var_name=f"param_{pid}",
                    pointee_type_id=pty.pointee_type,
                    index_path=(),
                )
            else:
                state.ssa[pid] = arg
        self._init_func_locals(fn, state)
        if not fn.blocks:
            return [(state, None)]
        outcomes = self._exec_region(fn, fn.blocks[0].label_id, pred_block=None, stop_blocks=set(), state=state, loop_ctx=None)
        results: list[tuple[ExecState, Any]] = []
        for reason, _target, _pred, st, ret_val in outcomes:
            if reason == "return":
                # Keep globals/wg/binding_writes, restore caller SSA & caller locals if needed
                out_st = st.clone()
                # Preserve caller SSA/locals only when returning into caller; top-level keeps callee ssa for inspection
                if saved_locals:
                    merged_locals = dict(saved_locals)
                    out_st.local_mem = merged_locals
                    out_st.ssa = {**saved_ssa, **{k: v for k, v in st.ssa.items() if k in self.mod.global_vars}}
                results.append((out_st, ret_val))
        return results

    def _exec_region(
        self,
        fn: SpvFunction,
        block_id: int,
        pred_block: int | None,
        stop_blocks: set[int],
        state: ExecState,
        loop_ctx: tuple[int, int] | None,
    ) -> list[tuple[str, int | None, int | None, ExecState, Any]]:
        cur_id = block_id
        cur_pred = pred_block
        while True:
            if cur_id in stop_blocks:
                return [("reached", cur_id, cur_pred, state, None)]
            blk = fn.block_map[cur_id]

            # Evaluate OpPhi nodes at block entry
            if blk.phis and cur_pred is not None:
                phi_vals = {}
                for phi in blk.phis:
                    ops = phi.operands
                    chosen = None
                    for i in range(0, len(ops), 2):
                        if ops[i + 1] == cur_pred:
                            chosen = state.ssa[ops[i]]
                            break
                    if chosen is None:
                        chosen = state.ssa[ops[0]]
                    phi_vals[phi.result_id] = chosen
                state.ssa.update(phi_vals)

            # Execute linear instructions
            for inst in blk.instructions:
                self._exec_inst(fn, inst, state)

            term = blk.terminator
            assert term is not None, f"Block %{cur_id} missing terminator"
            merge = blk.merge_inst

            if term.opcode == Op.Return:
                return [("return", None, cur_id, state, None)]
            if term.opcode == Op.ReturnValue:
                return [("return", None, cur_id, state, state.ssa[term.operands[0]])]
            if term.opcode == Op.Unreachable or term.opcode == Op.Kill:
                return []

            if merge is not None and merge.opcode == Op.LoopMerge:
                loop_merge_id = merge.operands[0]
                loop_cont_id = merge.operands[1]
                return self._exec_loop(fn, blk, cur_id, loop_merge_id, loop_cont_id, stop_blocks, state)

            if term.opcode == Op.Branch:
                cur_pred = cur_id
                cur_id = term.operands[0]
                continue

            if term.opcode == Op.Switch:
                sel_val = state.ssa[term.operands[0]]
                default_lbl = term.operands[1]
                lit_pairs = term.operands[2:]
                ci = _try_concrete_int(sel_val)
                target_lbl = default_lbl
                if ci is not None:
                    for j in range(0, len(lit_pairs), 2):
                        if lit_pairs[j] == ci:
                            target_lbl = lit_pairs[j + 1]
                            break
                if merge is not None and merge.opcode == Op.SelectionMerge:
                    merge_lbl = merge.operands[0]
                    sub_stops = stop_blocks | {merge_lbl}
                    outcomes = self._exec_region(fn, target_lbl, cur_id, sub_stops, state, loop_ctx)
                    cont_outcomes = [o for o in outcomes if o[0] == "reached" and o[1] == merge_lbl]
                    other_outcomes = [o for o in outcomes if not (o[0] == "reached" and o[1] == merge_lbl)]
                    if len(cont_outcomes) == 1:
                        cur_pred = cont_outcomes[0][2]
                        state = cont_outcomes[0][3]
                        cur_id = merge_lbl
                        if other_outcomes:
                            # Return early exits alongside continued execution
                            rest = self._exec_region(fn, cur_id, cur_pred, stop_blocks, state, loop_ctx)
                            return other_outcomes + rest
                        continue
                    return other_outcomes
                cur_pred = cur_id
                cur_id = target_lbl
                continue

            if term.opcode == Op.BranchConditional:
                cond_val = state.ssa[term.operands[0]]
                t_lbl = term.operands[1]
                f_lbl = term.operands[2]
                cb = _try_concrete_bool(cond_val)
                if cb is not None:
                    cur_pred = cur_id
                    cur_id = t_lbl if cb else f_lbl
                    continue

                zcond = _as_bool(cond_val)
                if merge is not None and merge.opcode == Op.SelectionMerge:
                    merge_lbl = merge.operands[0]
                    sub_stops = stop_blocks | {merge_lbl}
                    t_out = self._exec_region(fn, t_lbl, cur_id, sub_stops, state.clone(z3.And(state.path_cond, zcond)), loop_ctx)
                    f_out = self._exec_region(fn, f_lbl, cur_id, sub_stops, state.clone(z3.And(state.path_cond, z3.Not(zcond))), loop_ctx)

                    t_cont = [o for o in t_out if o[0] == "reached" and o[1] == merge_lbl]
                    f_cont = [o for o in f_out if o[0] == "reached" and o[1] == merge_lbl]
                    exits = [o for o in (t_out + f_out) if not (o[0] == "reached" and o[1] == merge_lbl)]

                    if len(t_cont) == 1 and len(f_cont) == 1:
                        merged = self._merge_states(zcond, state.path_cond, t_cont[0][3], f_cont[0][3], fn.block_map[merge_lbl], t_cont[0][2], f_cont[0][2])
                        cur_pred = None  # Phis already resolved into merged.ssa
                        state = merged
                        cur_id = merge_lbl
                        if exits:
                            return exits + self._exec_region(fn, cur_id, cur_pred, stop_blocks, state, loop_ctx)
                        continue
                    if len(t_cont) == 1 and not f_cont:
                        cur_pred = t_cont[0][2]
                        state = t_cont[0][3]
                        cur_id = merge_lbl
                        if exits:
                            return exits + self._exec_region(fn, cur_id, cur_pred, stop_blocks, state, loop_ctx)
                        continue
                    if len(f_cont) == 1 and not t_cont:
                        cur_pred = f_cont[0][2]
                        state = f_cont[0][3]
                        cur_id = merge_lbl
                        if exits:
                            return exits + self._exec_region(fn, cur_id, cur_pred, stop_blocks, state, loop_ctx)
                        continue
                    # Multiple or zero continuations
                    res = list(exits)
                    for o in t_cont + f_cont:
                        res.extend(self._exec_region(fn, merge_lbl, o[2], stop_blocks, o[3], loop_ctx))
                    return res

                # Unmerged conditional branch (rare)
                t_out = self._exec_region(fn, t_lbl, cur_id, stop_blocks, state.clone(z3.And(state.path_cond, zcond)), loop_ctx)
                f_out = self._exec_region(fn, f_lbl, cur_id, stop_blocks, state.clone(z3.And(state.path_cond, z3.Not(zcond))), loop_ctx)
                return t_out + f_out

            raise NotImplementedError(f"Unsupported terminator {term.opname} at word {term.word_offset}")

    def _is_feasible(self, cond: z3.BoolRef) -> bool:
        """Return False ONLY if `[*env_constraints, cond]` is proven UNSAT."""
        cb = _try_concrete_bool(cond)
        if cb is not None:
            return cb
        if not self.env.env_constraints:
            return True
        s = z3.Solver()
        s.set("timeout", 500)
        s.add(*self.env.env_constraints, _as_bool(cond))
        return s.check() != z3.unsat

    def _exec_loop(
        self,
        fn: SpvFunction,
        header_blk: Any,
        header_id: int,
        merge_id: int,
        cont_id: int,
        outer_stops: set[int],
        state: ExecState,
    ) -> list[tuple[str, int | None, int | None, ExecState, Any]]:
        """Execute a structured SPIR-V loop (unrolling bounded concrete loops, bounding symbolic loops)."""
        term = header_blk.terminator
        exits: list[tuple[str, int | None, int | None, ExecState, Any]] = []
        sub_stops = outer_stops | {merge_id, cont_id, header_id}
        iters = 0
        dynamic_iters = 0

        while True:
            if term.opcode == Op.BranchConditional:
                cond_val = state.ssa[term.operands[0]]
                t_lbl, f_lbl = term.operands[1], term.operands[2]
                cb = _try_concrete_bool(cond_val)
                if cb is not None:
                    next_lbl = t_lbl if cb else f_lbl
                    if next_lbl == merge_id:
                        break
                    if iters >= self.env.max_unroll_iters:
                        self.trace.loop_truncated.append((header_id, iters, "max_unroll_iters"))
                        break
                    iters += 1
                    body_out = self._exec_region(fn, next_lbl, header_id, sub_stops, state, (merge_id, cont_id))
                else:
                    # Symbolic loop condition
                    zcond = _as_bool(cond_val)
                    if f_lbl == merge_id:
                        cont_arm = t_lbl
                        cont_cond = z3.And(state.path_cond, zcond)
                        exit_cond = z3.And(state.path_cond, z3.Not(zcond))
                    elif t_lbl == merge_id:
                        cont_arm = f_lbl
                        cont_cond = z3.And(state.path_cond, z3.Not(zcond))
                        exit_cond = z3.And(state.path_cond, zcond)
                    else:
                        self.trace.loop_truncated.append((header_id, iters + dynamic_iters, "noncanonical_header"))
                        break

                    if self.env.env_constraints and not self._is_feasible(cont_cond):
                        # Continuation is infeasible under env_constraints: loop must exit here cleanly
                        exits.append(("reached", merge_id, header_id, state.clone(exit_cond), None))
                        return self._continue_after_loop(fn, merge_id, outer_stops, exits)

                    if dynamic_iters >= self.env.max_dynamic_iters:
                        self.trace.loop_truncated.append((header_id, iters + dynamic_iters, "max_dynamic_iters"))
                        break

                    must_continue = bool(self.env.env_constraints) and (not self._is_feasible(exit_cond))
                    if must_continue:
                        # Provably at least one more trip: do not emit dead exit or waste dynamic_iters budget
                        iters += 1
                    else:
                        dynamic_iters += 1
                        exits.append(("reached", merge_id, header_id, state.clone(exit_cond), None))
                    body_out = self._exec_region(fn, cont_arm, header_id, sub_stops, state.clone(cont_cond), (merge_id, cont_id))
            elif term.opcode == Op.Branch:
                next_lbl = term.operands[0]
                if next_lbl == merge_id:
                    break
                if iters >= self.env.max_unroll_iters:
                    self.trace.loop_truncated.append((header_id, iters, "max_unroll_iters"))
                    break
                if dynamic_iters >= self.env.max_dynamic_iters:
                    self.trace.loop_truncated.append((header_id, iters + dynamic_iters, "max_dynamic_iters"))
                    break
                iters += 1
                body_out = self._exec_region(fn, next_lbl, header_id, sub_stops, state, (merge_id, cont_id))
                live_exit = any(
                    r == "reached" and t == merge_id and (not self.env.env_constraints or self._is_feasible(st.path_cond))
                    for r, t, _p, st, _rv in body_out
                )
                live_cont = any(
                    r == "reached" and t in (cont_id, header_id) and (not self.env.env_constraints or self._is_feasible(st.path_cond))
                    for r, t, _p, st, _rv in body_out
                )
                if live_exit and live_cont:
                    dynamic_iters += 1
            else:
                break

            # Advance across continue block back to header if loop continued
            cont_states = []
            for reason, target, pred, st, rv in body_out:
                if self.env.env_constraints and not self._is_feasible(st.path_cond):
                    continue
                if reason == "reached" and target == cont_id:
                    c_out = self._exec_region(fn, cont_id, pred, outer_stops | {merge_id, header_id}, st, (merge_id, cont_id))
                    for cr, ct, cp, cst, crv in c_out:
                        if self.env.env_constraints and not self._is_feasible(cst.path_cond):
                            continue
                        if cr == "reached" and ct == header_id:
                            cont_states.append((cp, cst))
                        elif cr == "reached" and ct == merge_id:
                            exits.append((cr, ct, cp, cst, crv))
                        else:
                            exits.append((cr, ct, cp, cst, crv))
                elif reason == "reached" and target == header_id:
                    cont_states.append((pred, st))
                elif reason == "reached" and target == merge_id:
                    exits.append((reason, target, pred, st, rv))
                else:
                    exits.append((reason, target, pred, st, rv))

            if not cont_states:
                # Loop broke completely via exit arm(s)
                return self._continue_after_loop(fn, merge_id, outer_stops, exits)

            # Take surviving loop back-edge state and execute next header phis + instructions
            back_pred, back_st = cont_states[0]
            state = back_st
            if header_blk.phis:
                phi_vals = {}
                for phi in header_blk.phis:
                    ops = phi.operands
                    chosen = state.ssa[ops[0]]
                    for i in range(0, len(ops), 2):
                        if ops[i + 1] == back_pred:
                            chosen = state.ssa[ops[i]]
                            break
                    phi_vals[phi.result_id] = chosen
                state.ssa.update(phi_vals)
            for inst in header_blk.instructions:
                self._exec_inst(fn, inst, state)

        # Loop exited normally or reached iteration budget
        exits.append(("reached", merge_id, header_id, state, None))
        return self._continue_after_loop(fn, merge_id, outer_stops, exits)

    def _continue_after_loop(
        self,
        fn: SpvFunction,
        merge_id: int,
        outer_stops: set[int],
        exits: list[tuple[str, int | None, int | None, ExecState, Any]],
    ) -> list[tuple[str, int | None, int | None, ExecState, Any]]:
        merge_outcomes = [o for o in exits if o[0] == "reached" and o[1] == merge_id]
        other_outcomes = [o for o in exits if not (o[0] == "reached" and o[1] == merge_id)]
        if self.env.env_constraints:
            merge_outcomes = [o for o in merge_outcomes if self._is_feasible(o[3].path_cond)]
        if not merge_outcomes:
            return other_outcomes
        out = list(other_outcomes)
        for _reason, _target, m_pred, m_state, _rv in merge_outcomes:
            out.extend(self._exec_region(fn, merge_id, m_pred, outer_stops, m_state, None))
        return out

    def _merge_states(
        self,
        cond: z3.BoolRef,
        parent_cond: z3.BoolRef,
        st_t: ExecState,
        st_f: ExecState,
        merge_blk: Any,
        pred_t: int | None,
        pred_f: int | None,
    ) -> ExecState:
        out = st_t.clone(parent_cond)
        # Merge SSA values written by both or either
        all_keys = set(st_t.ssa.keys()) | set(st_f.ssa.keys())
        for k in all_keys:
            vt = st_t.ssa.get(k)
            vf = st_f.ssa.get(k)
            if vt is not None and vf is not None and vt is not vf:
                if not isinstance(vt, PointerRef) and not isinstance(vf, PointerRef):
                    out.ssa[k] = _ite_merge(cond, vt, vf)
            elif vf is not None and vt is None:
                out.ssa[k] = vf

        # Merge OpPhi instructions at merge_blk
        for phi in merge_blk.phis:
            ops = phi.operands
            vt = vf = None
            for i in range(0, len(ops), 2):
                if ops[i + 1] == pred_t:
                    vt = st_t.ssa.get(ops[i])
                if ops[i + 1] == pred_f:
                    vf = st_f.ssa.get(ops[i])
            if vt is not None and vf is not None:
                out.ssa[phi.result_id] = _ite_merge(cond, vt, vf)
            elif vt is not None:
                out.ssa[phi.result_id] = vt
            elif vf is not None:
                out.ssa[phi.result_id] = vf

        # Merge local_mem
        for k in set(st_t.local_mem.keys()) | set(st_f.local_mem.keys()):
            if k in st_t.local_mem and k in st_f.local_mem:
                out.local_mem[k] = _ite_merge(cond, st_t.local_mem[k], st_f.local_mem[k])

        # Merge wg_sym_arrays and wg_mem
        for k in st_t.wg_sym_arrays:
            if st_t.wg_sym_arrays[k] is not st_f.wg_sym_arrays[k]:
                out.wg_sym_arrays[k] = z3.If(cond, st_t.wg_sym_arrays[k], st_f.wg_sym_arrays[k])
        for k in st_t.wg_mem:
            merged_w = dict(st_t.wg_mem[k])
            for idx_k, vf in st_f.wg_mem[k].items():
                if idx_k in merged_w:
                    merged_w[idx_k] = _ite_merge(cond, merged_w[idx_k], vf)
                else:
                    merged_w[idx_k] = vf
            out.wg_mem[k] = merged_w

        # Accumulate conditional SSBO writes from both branches without duplicating pre-fork writes
        for b, ws in st_f.binding_writes.items():
            lst = out.binding_writes.setdefault(b, [])
            seen = {w.write_id for w in lst}
            for w in ws:
                if w.write_id not in seen:
                    lst.append(w)
                    seen.add(w.write_id)
        out.shuffle_xor_occ = {
            k: max(st_t.shuffle_xor_occ.get(k, 0), st_f.shuffle_xor_occ.get(k, 0))
            for k in set(st_t.shuffle_xor_occ) | set(st_f.shuffle_xor_occ)
        }
        return out

    def _access_chain(self, base_ptr: PointerRef, idx_vals: list[Any], state: ExecState, inst: SpvInstruction) -> PointerRef:
        cur_ty_id = base_ptr.pointee_type_id
        byte_off = base_ptr.byte_offset
        idx_path = list(base_ptr.index_path)

        for idx_val in idx_vals:
            ty = self.mod.types[cur_ty_id]
            ci = _try_concrete_int(idx_val)
            if ty.kind == "struct":
                assert ci is not None, f"Struct member index must be constant at %{inst.result_id}"
                off = self.mod.get_member_offset(cur_ty_id, ci)
                byte_off = self._add_off(byte_off, off)
                idx_path.append(ci)
                cur_ty_id = ty.member_types[ci]
            elif ty.kind in ("array", "runtime_array"):
                stride = self.mod.get_array_stride(cur_ty_id)
                if stride is None:
                    if self.mod.types[ty.elem_type].kind == "coopmat":
                        stride = 0
                    else:
                        stride = self.mod.type_byte_size(ty.elem_type, self.const_env)
                if base_ptr.storage_class == StorageClass.Workgroup and ty.kind == "array":
                    arr_len = int(self.const_env[ty.length_id])
                    self.trace.wg_accesses.append(
                        MemAccess(
                            kind="index",
                            storage_class="Workgroup",
                            var_name=base_ptr.var_name,
                            binding=None,
                            byte_offset=byte_off,
                            elem_bytes=stride,
                            indices=(idx_val,),
                            array_dims=(arr_len,),
                            value=None,
                            path_cond=state.path_cond,
                            word_offset=inst.word_offset,
                            ssa_id=inst.result_id,
                        )
                    )
                scaled = ci * stride if ci is not None else (_as_bv(idx_val, 32) * z3.BitVecVal(stride, 32))
                byte_off = self._add_off(byte_off, scaled)
                idx_path.append(ci if ci is not None else idx_val)
                cur_ty_id = ty.elem_type
            elif ty.kind == "vector":
                elem_bytes = self.mod.type_byte_size(ty.elem_type, self.const_env)
                scaled = ci * elem_bytes if ci is not None else (_as_bv(idx_val, 32) * z3.BitVecVal(elem_bytes, 32))
                byte_off = self._add_off(byte_off, scaled)
                idx_path.append(ci if ci is not None else idx_val)
                cur_ty_id = ty.elem_type
            elif ty.kind == "matrix":
                col_bytes = self.mod.type_byte_size(ty.elem_type, self.const_env)
                scaled = ci * col_bytes if ci is not None else (_as_bv(idx_val, 32) * z3.BitVecVal(col_bytes, 32))
                byte_off = self._add_off(byte_off, scaled)
                idx_path.append(ci if ci is not None else idx_val)
                cur_ty_id = ty.elem_type
            elif ty.kind == "coopmat":
                elem_bytes = self.mod.type_byte_size(ty.elem_type, self.const_env)
                scaled = ci * elem_bytes if ci is not None else (_as_bv(idx_val, 32) * z3.BitVecVal(elem_bytes, 32))
                byte_off = self._add_off(byte_off, scaled)
                idx_path.append(ci if ci is not None else idx_val)
                cur_ty_id = ty.elem_type
            else:
                raise NotImplementedError(f"AccessChain through {ty.kind} at word {inst.word_offset}")

        return PointerRef(
            storage_class=base_ptr.storage_class,
            var_id=base_ptr.var_id,
            var_name=base_ptr.var_name,
            pointee_type_id=cur_ty_id,
            binding=base_ptr.binding,
            byte_offset=byte_off,
            index_path=tuple(idx_path),
        )

    @staticmethod
    def _add_off(a: Any, b: Any) -> Any:
        ca, cb = _try_concrete_int(a), _try_concrete_int(b)
        if ca is not None and cb is not None:
            return (ca + cb) & 0xFFFFFFFF
        return _as_bv(a, 32) + _as_bv(b, 32)

    def _read_bytes_as_type(self, mem_arr: z3.ArrayRef, byte_off: Any, type_id: int) -> Any:
        ty = self.mod.types[type_id]
        off_bv = _as_bv(byte_off, 32)
        if ty.kind == "int":
            nbytes = ty.width // 8
            if nbytes == 1:
                return z3.Select(mem_arr, off_bv)
            bytes_le = [z3.Select(mem_arr, off_bv + z3.BitVecVal(k, 32)) for k in range(nbytes)]
            return z3.Concat(*reversed(bytes_le))
        if ty.kind == "float":
            nbytes = ty.width // 8
            bytes_le = [z3.Select(mem_arr, off_bv + z3.BitVecVal(k, 32)) for k in range(nbytes)]
            bv = z3.Concat(*reversed(bytes_le))
            return fsmt.bv16_to_fp16(bv) if ty.width == 16 else fsmt.bv32_to_fp32(bv)
        if ty.kind == "vector":
            elem_sz = self.mod.type_byte_size(ty.elem_type, self.const_env)
            return tuple(
                self._read_bytes_as_type(mem_arr, off_bv + z3.BitVecVal(i * elem_sz, 32), ty.elem_type)
                for i in range(ty.count)
            )
        if ty.kind == "matrix":
            col_sz = self.mod.type_byte_size(ty.elem_type, self.const_env)
            return tuple(
                self._read_bytes_as_type(mem_arr, off_bv + z3.BitVecVal(i * col_sz, 32), ty.elem_type)
                for i in range(ty.count)
            )
        if ty.kind == "struct":
            return [
                self._read_bytes_as_type(mem_arr, off_bv + z3.BitVecVal(self.mod.get_member_offset(type_id, i), 32), mt)
                for i, mt in enumerate(ty.member_types)
            ]
        raise NotImplementedError(f"StorageBuffer load for type kind {ty.kind}")

    def _load_ptr(self, ptr: PointerRef, state: ExecState, inst: SpvInstruction) -> Any:
        if ptr.storage_class == StorageClass.Input:
            builtin = self.mod.get_builtin(ptr.var_id)
            assert builtin is not None
            val = self.env.builtin_value(builtin, self._local_size)
            for idx in ptr.index_path:
                val = val[idx]
            return val

        if ptr.storage_class == StorageClass.PushConstant:
            off_int = _try_concrete_int(ptr.byte_offset)
            assert off_int is not None
            key = (off_int, ptr.pointee_type_id)
            if key not in self.push_const_cache:
                field_name = self._push_constant_name(off_int)
                short_name = field_name[2:] if field_name.startswith("p.") else field_name
                if off_int in self.env.push_constants:
                    self.push_const_cache[key] = self.env.push_constants[off_int]
                elif field_name in self.env.push_constants:
                    self.push_const_cache[key] = self.env.push_constants[field_name]
                elif short_name in self.env.push_constants:
                    self.push_const_cache[key] = self.env.push_constants[short_name]
                else:
                    ty = self.mod.types[ptr.pointee_type_id]
                    self.push_const_cache[key] = z3.BitVec(field_name, ty.width if ty.width else 32)
            return self.push_const_cache[key]

        if ptr.storage_class == StorageClass.StorageBuffer:
            assert ptr.binding is not None
            mem_arr = self._binding_mem(ptr.binding)
            val = self._read_bytes_as_type(mem_arr, ptr.byte_offset, ptr.pointee_type_id)
            self.trace.mem_accesses.append(
                MemAccess(
                    kind="load",
                    storage_class="StorageBuffer",
                    var_name=ptr.var_name,
                    binding=ptr.binding,
                    byte_offset=ptr.byte_offset,
                    elem_bytes=self.mod.type_byte_size(ptr.pointee_type_id, self.const_env),
                    indices=ptr.index_path,
                    array_dims=(),
                    value=val,
                    path_cond=state.path_cond,
                    word_offset=inst.word_offset,
                    ssa_id=inst.result_id,
                )
            )
            return val

        if ptr.storage_class == StorageClass.Workgroup:
            ci_path = tuple(_try_concrete_int(x) for x in ptr.index_path)
            base_var = self.mod.global_vars[ptr.var_id]
            leaf_tid, dims = self._wg_leaf_type_and_dims(base_var.pointee_type_id)
            epoch_ov = self.env.wg_barrier_mem_overrides.get(state.barrier_epoch, {})
            if all(x is not None for x in ci_path) and ci_path in state.wg_mem[ptr.var_id]:
                val = state.wg_mem[ptr.var_id][ci_path]  # type: ignore[index]
            elif all(x is not None for x in ci_path) and (ptr.var_name, ci_path) in epoch_ov:
                val = epoch_ov[(ptr.var_name, ci_path)]
            elif len(ptr.index_path) >= len(dims) and dims and ptr.var_id in state.wg_sym_arrays:
                lin = self._wg_linear_index(ptr.index_path[: len(dims)], dims)
                raw_bits = z3.Select(state.wg_sym_arrays[ptr.var_id], lin)
                val = self._unpack_wg_bits(leaf_tid, raw_bits)
                for rem_idx in ptr.index_path[len(dims) :]:
                    rci = _try_concrete_int(rem_idx)
                    val = val[rci] if rci is not None else val[0]
            else:
                val = self._default_val_for_type(ptr.pointee_type_id)
            self.trace.wg_accesses.append(
                MemAccess(
                    kind="load",
                    storage_class="Workgroup",
                    var_name=ptr.var_name,
                    binding=None,
                    byte_offset=ptr.byte_offset,
                    elem_bytes=self.mod.type_byte_size(ptr.pointee_type_id, self.const_env),
                    indices=ptr.index_path,
                    array_dims=(),
                    value=val,
                    path_cond=state.path_cond,
                    word_offset=inst.word_offset,
                    ssa_id=inst.result_id,
                    barrier_epoch=state.barrier_epoch,
                )
            )
            return val

        if ptr.storage_class in (StorageClass.Function, StorageClass.Private):
            return self._read_nested(state.local_mem[ptr.var_id], ptr.index_path)

        raise NotImplementedError(f"Load from storage class {ptr.storage_class}")

    def _wg_leaf_type_and_dims(self, type_id: int) -> tuple[int, tuple[int, ...]]:
        dims: list[int] = []
        cur = type_id
        while True:
            ty = self.mod.types[cur]
            if ty.kind == "array":
                dims.append(int(self.const_env[ty.length_id]))
                cur = ty.elem_type
            else:
                return cur, tuple(dims)

    @staticmethod
    def _wg_linear_index(indices: tuple[Any, ...], dims: tuple[int, ...]) -> z3.BitVecRef:
        lin = _as_bv(indices[0], 32)
        for idx, dim in zip(indices[1:], dims[1:]):
            lin = lin * z3.BitVecVal(dim, 32) + _as_bv(idx, 32)
        return lin

    def _unpack_wg_bits(self, type_id: int, raw: z3.BitVecRef) -> Any:
        ty = self.mod.types[type_id]
        if ty.kind == "vector":
            ebits = self.mod.type_byte_size(ty.elem_type, self.const_env) * 8
            return tuple(
                self._unpack_wg_bits(ty.elem_type, z3.Extract((i + 1) * ebits - 1, i * ebits, raw))
                for i in range(ty.count)
            )
        if ty.kind == "float" and ty.width == 16:
            return fsmt.bv16_to_fp16(z3.Extract(15, 0, raw))
        if ty.kind == "float" and ty.width == 32:
            return fsmt.bv32_to_fp32(z3.Extract(31, 0, raw))
        if ty.kind == "int":
            return z3.Extract(ty.width - 1, 0, raw)
        return raw

    def _pack_wg_bits(self, type_id: int, val: Any) -> z3.BitVecRef | None:
        ty = self.mod.types[type_id]
        if ty.kind == "vector":
            parts = [self._pack_wg_bits(ty.elem_type, v) for v in val]
            if any(p is None for p in parts):
                return None
            return z3.Concat(*reversed(parts))  # type: ignore[arg-type]
        if ty.kind == "float" and ty.width == 16:
            return fsmt.fp16_to_bv16(self._to_fp16(val))
        if ty.kind == "float" and ty.width == 32:
            return fsmt.fp32_to_bv32(self._to_fp32(val))
        if ty.kind == "int":
            return _as_bv(val, ty.width)
        return None

    def _store_ptr(self, ptr: PointerRef, val: Any, state: ExecState, inst: SpvInstruction) -> None:
        if ptr.storage_class in (StorageClass.Function, StorageClass.Private):
            if not ptr.index_path:
                state.local_mem[ptr.var_id] = val
            else:
                self._write_nested(state.local_mem[ptr.var_id], ptr.index_path, val)
            return

        if ptr.storage_class == StorageClass.Workgroup:
            ci_path = tuple(_try_concrete_int(x) for x in ptr.index_path)
            base_var = self.mod.global_vars[ptr.var_id]
            leaf_tid, dims = self._wg_leaf_type_and_dims(base_var.pointee_type_id)
            if all(x is not None for x in ci_path):
                state.wg_mem[ptr.var_id][ci_path] = val  # type: ignore[index]
            if len(ptr.index_path) == len(dims) and dims and ptr.var_id in state.wg_sym_arrays:
                packed = self._pack_wg_bits(leaf_tid, val)
                if packed is not None:
                    lin = self._wg_linear_index(ptr.index_path, dims)
                    state.wg_sym_arrays[ptr.var_id] = z3.Store(state.wg_sym_arrays[ptr.var_id], lin, packed)
            self.trace.wg_accesses.append(
                MemAccess(
                    kind="store",
                    storage_class="Workgroup",
                    var_name=ptr.var_name,
                    binding=None,
                    byte_offset=ptr.byte_offset,
                    elem_bytes=self.mod.type_byte_size(ptr.pointee_type_id, self.const_env),
                    indices=ptr.index_path,
                    array_dims=(),
                    value=val,
                    path_cond=state.path_cond,
                    word_offset=inst.word_offset,
                    ssa_id=None,
                    barrier_epoch=state.barrier_epoch,
                )
            )
            return

        if ptr.storage_class == StorageClass.StorageBuffer:
            assert ptr.binding is not None
            wid = self._next_write_id
            self._next_write_id += 1
            ma = MemAccess(
                kind="store",
                storage_class="StorageBuffer",
                var_name=ptr.var_name,
                binding=ptr.binding,
                byte_offset=ptr.byte_offset,
                elem_bytes=self.mod.type_byte_size(ptr.pointee_type_id, self.const_env),
                indices=ptr.index_path,
                array_dims=(),
                value=val,
                path_cond=state.path_cond,
                word_offset=inst.word_offset,
                ssa_id=None,
                write_id=wid,
            )
            state.binding_writes.setdefault(ptr.binding, []).append(ma)
            self.trace.mem_accesses.append(ma)
            return

        raise NotImplementedError(f"Store to storage class {ptr.storage_class}")

    def _read_nested(self, container: Any, path: tuple[Any, ...]) -> Any:
        cur = container
        for idx in path:
            ci = _try_concrete_int(idx)
            if ci is not None:
                cur = cur[ci]
            else:
                # Linear mux over container elements
                zbv = _as_bv(idx, 32)
                acc = cur[0]
                for i in range(1, len(cur)):
                    acc = _ite_merge(zbv == i, cur[i], acc)
                cur = acc
        return cur

    def _write_nested(self, container: Any, path: tuple[Any, ...], val: Any) -> None:
        if len(path) == 1:
            ci = _try_concrete_int(path[0])
            if ci is not None:
                container[ci] = val
            else:
                zbv = _as_bv(path[0], 32)
                for i in range(len(container)):
                    container[i] = _ite_merge(zbv == i, val, container[i])
            return
        ci0 = _try_concrete_int(path[0])
        if ci0 is not None:
            if isinstance(container[ci0], tuple):
                lst = list(container[ci0])
                self._write_nested(lst, path[1:], val)
                container[ci0] = tuple(lst)
            else:
                self._write_nested(container[ci0], path[1:], val)
        else:
            zbv = _as_bv(path[0], 32)
            for i in range(len(container)):
                sub_copy = copy.deepcopy(container[i])
                if isinstance(sub_copy, tuple):
                    sub_lst = list(sub_copy)
                    self._write_nested(sub_lst, path[1:], val)
                    sub_copy = tuple(sub_lst)
                else:
                    self._write_nested(sub_copy, path[1:], val)
                container[i] = _ite_merge(zbv == i, sub_copy, container[i])

    def _push_constant_name(self, byte_off: int) -> str:
        idx_guess = byte_off // 4
        if self.env.pc_fields and 0 <= idx_guess < len(self.env.pc_fields) and byte_off % 4 == 0:
            return f"p.{self.env.pc_fields[idx_guess]}"
        for _vid, v in self.mod.global_vars.items():
            if v.storage_class == StorageClass.PushConstant:
                st = self.mod.types[v.pointee_type_id]
                for idx, _mt in enumerate(st.member_types):
                    if self.mod.get_member_offset(v.pointee_type_id, idx) == byte_off:
                        mname = self.mod.member_names.get((v.pointee_type_id, idx))
                        if mname:
                            return f"p.{mname}"
        return f"p.off_{byte_off}"

    def _to_fp16(self, v: Any) -> z3.FPRef:
        if isinstance(v, z3.FPRef):
            return v if v.sort() == z3.Float16() else fsmt.fp32_to_fp16(v)
        return fsmt.fp16_from_float(float(v))

    def _to_fp32(self, v: Any) -> z3.FPRef:
        if isinstance(v, z3.FPRef):
            return v if v.sort() == z3.Float32() else fsmt.fp16_to_fp32(v)
        return fsmt.fp32_from_float(float(v))

    def _fp_width(self, type_id: int) -> int:
        ty = self.mod.types[type_id]
        if ty.kind == "float":
            return ty.width
        if ty.kind in ("vector", "coopmat"):
            return self.mod.types[ty.elem_type].width
        return 32

    def _int_width(self, type_id: int) -> int:
        ty = self.mod.types[type_id]
        if ty.kind == "int":
            return ty.width
        if ty.kind in ("vector", "coopmat"):
            return self.mod.types[ty.elem_type].width
        return 32

    def _int_signed(self, type_id: int) -> bool:
        ty = self.mod.types[type_id]
        if ty.kind == "int":
            return ty.signed
        if ty.kind in ("vector", "coopmat"):
            return self.mod.types[ty.elem_type].signed
        return False

    def _type_desc(self, type_id: int) -> str:
        ty = self.mod.types[type_id]
        if ty.kind == "float":
            return f"f{ty.width}"
        if ty.kind == "int":
            return f"{'i' if ty.signed else 'u'}{ty.width}"
        if ty.kind == "vector":
            return f"v{ty.count}{self._type_desc(ty.elem_type)}"
        return ty.kind

    def _exec_inst(self, fn: SpvFunction, inst: SpvInstruction, state: ExecState) -> None:
        op = inst.opcode
        ops = inst.operands
        res = inst.result_id
        rty = inst.type_id
        ssa = state.ssa

        if op == Op.ControlBarrier:
            self.trace.barrier_events.append((state.barrier_epoch, inst.word_offset))
            state.barrier_epoch += 1
            if self.env.wg_barrier_mem_overrides:
                for wk in state.wg_mem:
                    state.wg_mem[wk].clear()
                epoch_ov = self.env.wg_barrier_mem_overrides.get(state.barrier_epoch, {})
                if epoch_ov:
                    for wk, base_var in self.mod.global_vars.items():
                        if wk not in state.wg_sym_arrays:
                            continue
                        vname = self.mod.names.get(wk, f"g_{wk}")
                        leaf_tid, dims = self._wg_leaf_type_and_dims(base_var.pointee_type_id)
                        if not dims:
                            continue
                        arr = state.wg_sym_arrays[wk]
                        for (ov_vname, ov_idx), ov_val in epoch_ov.items():
                            if ov_vname == vname and len(ov_idx) == len(dims):
                                packed = self._pack_wg_bits(leaf_tid, ov_val)
                                if packed is not None:
                                    lin = self._wg_linear_index(ov_idx, dims)
                                    arr = z3.Store(arr, lin, packed)
                        state.wg_sym_arrays[wk] = arr
            return

        if op in (Op.MemoryBarrier, Op.Nop, Op.Line, Op.NoLine):
            return

        if op == Op.CopyObject:
            ssa[res] = ssa[ops[0]]
            return

        if op in (Op.AccessChain, Op.InBoundsAccessChain):
            base = ssa[ops[0]]
            idxs = [ssa[i] for i in ops[1:]]
            ssa[res] = self._access_chain(base, idxs, state, inst)
            return

        if op == Op.Load:
            ssa[res] = self._load_ptr(ssa[ops[0]], state, inst)
            return

        if op == Op.Store:
            self._store_ptr(ssa[ops[0]], ssa[ops[1]], state, inst)
            return

        if op == Op.FunctionCall:
            callee = self.mod.functions[ops[0]]
            cargs = [ssa[a] for a in ops[1:]]
            outcomes = self._call_function(callee, cargs, state)
            assert outcomes, f"FunctionCall %{ops[0]} returned 0 paths"
            if len(outcomes) == 1:
                new_st, rval = outcomes[0]
                state.local_mem = new_st.local_mem
                state.wg_mem = new_st.wg_mem
                state.wg_sym_arrays = new_st.wg_sym_arrays
                state.binding_writes = new_st.binding_writes
                state.path_cond = new_st.path_cond
                state.barrier_epoch = new_st.barrier_epoch
                if res is not None:
                    ssa[res] = rval
            else:
                # Merge multiple return states
                merged_st = outcomes[0][0]
                merged_rv = outcomes[0][1]
                for st_k, rv_k in outcomes[1:]:
                    c_k = st_k.path_cond
                    for b, ws in st_k.binding_writes.items():
                        merged_st.binding_writes.setdefault(b, []).extend(ws)
                    if merged_rv is not None and rv_k is not None:
                        merged_rv = _ite_merge(c_k, rv_k, merged_rv)
                state.wg_mem = merged_st.wg_mem
                state.wg_sym_arrays = merged_st.wg_sym_arrays
                state.binding_writes = merged_st.binding_writes
                state.barrier_epoch = merged_st.barrier_epoch
                if res is not None:
                    ssa[res] = merged_rv
            return

        if op == Op.CompositeConstruct:
            rty_obj = self.mod.types.get(rty)
            if rty_obj is not None and rty_obj.kind == "coopmat" and len(ops) == 1:
                ssa[res] = [ssa[ops[0]]] * self._coopmat_len(rty_obj)
            else:
                ssa[res] = tuple(ssa[a] for a in ops)
            return

        if op == Op.CompositeExtract:
            cur = ssa[ops[0]]
            for idx in ops[1:]:
                cur = cur[idx]
            ssa[res] = cur
            return

        if op == Op.CompositeInsert:
            obj = ssa[ops[0]]
            comp = list(ssa[ops[1]])
            comp[ops[2]] = obj
            ssa[res] = tuple(comp)
            return

        if op == Op.VectorShuffle:
            v1 = ssa[ops[0]]
            v2 = ssa[ops[1]]
            n1 = len(v1)
            ssa[res] = tuple(v1[i] if i < n1 else v2[i - n1] for i in ops[2:])
            return

        if op == Op.VectorExtractDynamic:
            vec = ssa[ops[0]]
            idx = ssa[ops[1]]
            ci = _try_concrete_int(idx)
            if ci is not None:
                ssa[res] = vec[ci]
            else:
                zbv = _as_bv(idx, 32)
                acc = vec[0]
                for i in range(1, len(vec)):
                    acc = _ite_merge(zbv == i, vec[i], acc)
                ssa[res] = acc
            return

        if op == Op.Bitcast:
            src = ssa[ops[0]]
            src_ty_id = self.mod.inst_by_id[ops[0]].type_id if ops[0] in self.mod.inst_by_id else None
            dst_ty = self.mod.types[rty]
            if dst_ty.kind == "vector" and dst_ty.count == 2 and self.mod.types[dst_ty.elem_type].kind == "float" and self.mod.types[dst_ty.elem_type].width == 16:
                bv32 = self._pack_any_to_bv(src, src_ty_id, 32)
                val = fsmt.unpack_float2x16(bv32)
                self.trace.bitcasts.append(BitcastEvent(inst.word_offset, res, bv32, "v2half", val, state.path_cond))
                ssa[res] = val
                return
            total_bits = self.mod.type_byte_size(rty, self.const_env) * 8
            bv = self._pack_any_to_bv(src, src_ty_id, total_bits)
            val = self._unpack_bv_to_type(bv, rty)
            if dst_ty.kind == "float":
                self.trace.bitcasts.append(BitcastEvent(inst.word_offset, res, bv, f"f{dst_ty.width}", val, state.path_cond))
            ssa[res] = val
            return

        if op in (Op.UConvert, Op.SConvert):
            src = ssa[ops[0]]
            dst_ty = self.mod.types[rty]
            is_s = op == Op.SConvert
            if dst_ty.kind == "vector":
                w = self.mod.types[dst_ty.elem_type].width
                ssa[res] = tuple(self._conv_int(x, w, is_s) for x in src)
            else:
                ssa[res] = self._conv_int(src, dst_ty.width, is_s)
            return

        if op == Op.FConvert:
            src = ssa[ops[0]]
            dst_ty = self.mod.types[rty]
            if dst_ty.kind == "vector":
                w = self.mod.types[dst_ty.elem_type].width
                val = tuple(self._to_fp16(x) if w == 16 else self._to_fp32(x) for x in src)
            elif dst_ty.kind == "coopmat":
                w = self.mod.types[dst_ty.elem_type].width
                val = [self._to_fp16(x) if w == 16 else self._to_fp32(x) for x in src]
            else:
                w = dst_ty.width
                val = self._to_fp16(src) if dst_ty.width == 16 else self._to_fp32(src)
            self.trace.float_ops.append(FloatOpEvent("FConvert", inst.word_offset, res, w, (src,), val, state.path_cond))
            ssa[res] = val
            return

        if op in (Op.ConvertSToF, Op.ConvertUToF):
            src = ssa[ops[0]]
            dst_ty = self.mod.types[rty]
            w = self._fp_width(rty)
            fsort = z3.Float16() if w == 16 else z3.Float32()
            src_ty_id = self.mod.inst_by_id[ops[0]].type_id if ops[0] in self.mod.inst_by_id else None
            src_w = self._int_width(src_ty_id) if src_ty_id else 32
            fn_conv = z3.fpSignedToFP if op == Op.ConvertSToF else z3.fpUnsignedToFP

            def one_i2f(x: Any) -> z3.FPRef:
                bv = _as_sbv(x, src_w) if op == Op.ConvertSToF else _as_bv(x, src_w)
                return fn_conv(fsmt.rne(), bv, fsort)

            val = tuple(one_i2f(x) for x in src) if dst_ty.kind == "vector" else one_i2f(src)
            self.trace.i2f_ops.append(IntToFloatEvent(op == Op.ConvertSToF, inst.word_offset, res, src, val, state.path_cond))
            ssa[res] = val
            return

        if op in (Op.ConvertFToS, Op.ConvertFToU):
            src = ssa[ops[0]]
            dst_ty = self.mod.types[rty]
            w = self._int_width(rty)
            fn_f2i = z3.fpToSBV if op == Op.ConvertFToS else z3.fpToUBV
            ssa[res] = (
                tuple(fn_f2i(fsmt.rne(), x, z3.BitVecSort(w)) for x in src)
                if dst_ty.kind == "vector"
                else fn_f2i(fsmt.rne(), src, z3.BitVecSort(w))
            )
            return

        if op == Op.ExtInst:
            ext_op = ops[1]
            args = [ssa[a] for a in ops[2:]]
            val = self._eval_glsl_ext(ext_op, rty, args)
            if ext_op == GLSLstd450.Fma:
                self.trace.float_ops.append(FloatOpEvent("Fma", inst.word_offset, res, self._fp_width(rty), tuple(args), val, state.path_cond))
            ssa[res] = val
            return

        # Integer arithmetic & bitwise ops (scalar or vector)
        if op in (
            Op.IAdd, Op.ISub, Op.IMul, Op.UDiv, Op.SDiv, Op.UMod, Op.SRem, Op.SMod,
            Op.BitwiseAnd, Op.BitwiseOr, Op.BitwiseXor,
            Op.ShiftLeftLogical, Op.ShiftRightLogical, Op.ShiftRightArithmetic,
        ):
            ssa[res] = self._eval_int_binop(op, rty, ssa[ops[0]], ssa[ops[1]])
            return

        if op == Op.UMulExtended:
            a = _as_bv(ssa[ops[0]], 32)
            b = _as_bv(ssa[ops[1]], 32)
            prod = z3.ZeroExt(32, a) * z3.ZeroExt(32, b)
            ssa[res] = (z3.Extract(31, 0, prod), z3.Extract(63, 32, prod))
            return

        if op == Op.Not:
            ssa[res] = self._eval_int_unop(lambda x, w: ~x, rty, ssa[ops[0]])
            return

        if op == Op.SNegate:
            ssa[res] = self._eval_int_unop(lambda x, w: -x, rty, ssa[ops[0]])
            return

        if op == Op.BitCount:
            bv = _as_bv(ssa[ops[0]], 32)
            ssa[res] = fsmt.bv32_popcount(bv)
            return

        if op in (Op.BitFieldUExtract, Op.BitFieldSExtract):
            base = _as_bv(ssa[ops[0]], 32)
            offset = _as_bv(ssa[ops[1]], 32)
            count = _as_bv(ssa[ops[2]], 32)
            co = _try_concrete_int(offset)
            cc = _try_concrete_int(count)
            if co is not None and cc is not None:
                if cc == 0:
                    ssa[res] = z3.BitVecVal(0, 32)
                else:
                    ext = z3.Extract(co + cc - 1, co, base)
                    ssa[res] = z3.SignExt(32 - cc, ext) if op == Op.BitFieldSExtract else z3.ZeroExt(32 - cc, ext)
            else:
                shifted = z3.LShR(base, offset)
                mask = (z3.BitVecVal(1, 32) << count) - z3.BitVecVal(1, 32)
                ext_val = shifted & mask
                if op == Op.BitFieldSExtract:
                    sign_bit = z3.If(
                        count == z3.BitVecVal(0, 32),
                        z3.BitVecVal(0, 32),
                        z3.BitVecVal(1, 32) << (count - z3.BitVecVal(1, 32)),
                    )
                    ext_val = z3.If(count == z3.BitVecVal(0, 32), z3.BitVecVal(0, 32), (ext_val ^ sign_bit) - sign_bit)
                ssa[res] = ext_val
            return

        # Integer comparisons
        if op in (
            Op.IEqual, Op.INotEqual,
            Op.UGreaterThan, Op.UGreaterThanEqual, Op.ULessThan, Op.ULessThanEqual,
            Op.SGreaterThan, Op.SGreaterThanEqual, Op.SLessThan, Op.SLessThanEqual,
        ):
            ssa[res] = self._eval_int_cmp(op, ops[0], ops[1], ssa[ops[0]], ssa[ops[1]])
            return

        # Logical & Select
        if op == Op.LogicalNot:
            v = ssa[ops[0]]
            cb = _try_concrete_bool(v)
            ssa[res] = (not cb) if cb is not None else z3.Not(_as_bool(v))
            return

        if op == Op.LogicalAnd:
            a, b = ssa[ops[0]], ssa[ops[1]]
            ca, cb = _try_concrete_bool(a), _try_concrete_bool(b)
            if ca is False or cb is False:
                ssa[res] = False
            elif ca is True and cb is True:
                ssa[res] = True
            else:
                ssa[res] = z3.simplify(z3.And(_as_bool(a), _as_bool(b)))
            return

        if op == Op.LogicalOr:
            a, b = ssa[ops[0]], ssa[ops[1]]
            ca, cb = _try_concrete_bool(a), _try_concrete_bool(b)
            if ca is True or cb is True:
                ssa[res] = True
            elif ca is False and cb is False:
                ssa[res] = False
            else:
                ssa[res] = z3.simplify(z3.Or(_as_bool(a), _as_bool(b)))
            return

        if op in (Op.LogicalEqual, Op.LogicalNotEqual):
            a, b = _as_bool(ssa[ops[0]]), _as_bool(ssa[ops[1]])
            ssa[res] = z3.simplify((a == b) if op == Op.LogicalEqual else (a != b))
            return

        if op == Op.Select:
            c = ssa[ops[0]]
            vt, vf = ssa[ops[1]], ssa[ops[2]]
            if isinstance(c, tuple):
                ssa[res] = tuple(_ite_merge(_as_bool(ci), x, y) for ci, x, y in zip(c, vt, vf))
            else:
                cb = _try_concrete_bool(c)
                if cb is not None:
                    ssa[res] = vt if cb else vf
                else:
                    ssa[res] = _ite_merge(_as_bool(c), vt, vf)
            return

        # Floating point ops
        if op == Op.FNegate:
            ssa[res] = self._eval_fp_map(rty, lambda x: -x, ssa[ops[0]])
            return
        if op == Op.FAdd:
            val = self._eval_fp_map2(rty, lambda a, b: a + b, ssa[ops[0]], ssa[ops[1]])
            self.trace.float_ops.append(FloatOpEvent("FAdd", inst.word_offset, res, self._fp_width(rty), (ssa[ops[0]], ssa[ops[1]]), val, state.path_cond))
            ssa[res] = val
            return
        if op == Op.FSub:
            val = self._eval_fp_map2(rty, lambda a, b: a - b, ssa[ops[0]], ssa[ops[1]])
            self.trace.float_ops.append(FloatOpEvent("FSub", inst.word_offset, res, self._fp_width(rty), (ssa[ops[0]], ssa[ops[1]]), val, state.path_cond))
            ssa[res] = val
            return
        if op == Op.FMul:
            val = self._eval_fp_map2(rty, lambda a, b: a * b, ssa[ops[0]], ssa[ops[1]])
            self.trace.float_ops.append(FloatOpEvent("FMul", inst.word_offset, res, self._fp_width(rty), (ssa[ops[0]], ssa[ops[1]]), val, state.path_cond))
            ssa[res] = val
            return
        if op == Op.FDiv:
            ssa[res] = self._eval_fp_map2(rty, lambda a, b: a / b, ssa[ops[0]], ssa[ops[1]])
            return
        if op == Op.VectorTimesScalar:
            vec = ssa[ops[0]]
            sc = ssa[ops[1]]
            w = self._fp_width(rty)
            conv = self._to_fp16 if w == 16 else self._to_fp32
            sc_fp = conv(sc)
            ssa[res] = tuple(conv(v) * sc_fp for v in vec)
            return

        if op in (Op.FOrdEqual, Op.FOrdNotEqual, Op.FOrdLessThan, Op.FOrdLessThanEqual, Op.FOrdGreaterThan, Op.FOrdGreaterThanEqual):
            a, b = ssa[ops[0]], ssa[ops[1]]
            w = self._fp_width(self.mod.inst_by_id[ops[0]].type_id) if ops[0] in self.mod.inst_by_id else 32
            conv = self._to_fp16 if w == 16 else self._to_fp32
            fa, fb = conv(a), conv(b)
            cmp_map = {
                Op.FOrdEqual: fa == fb,
                Op.FOrdNotEqual: z3.fpNEQ(fa, fb),
                Op.FOrdLessThan: z3.fpLT(fa, fb),
                Op.FOrdLessThanEqual: z3.fpLEQ(fa, fb),
                Op.FOrdGreaterThan: z3.fpGT(fa, fb),
                Op.FOrdGreaterThanEqual: z3.fpGEQ(fa, fb),
            }
            ssa[res] = cmp_map[op]
            return

        if op == Op.IsNan:
            ssa[res] = z3.fpIsNaN(ssa[ops[0]])
            return
        if op == Op.IsInf:
            ssa[res] = z3.fpIsInf(ssa[ops[0]])
            return

        # Subgroup ops
        if op == Op.GroupNonUniformBallot:
            pred = _as_bool(ssa[ops[1]])
            sym = z3.BitVec(f"ballot_{res}", 32)
            self.trace.subgroup_events.append(("ballot", (res, pred), state.path_cond))
            ov = self.env.subgroup_ballot_overrides.get(res, sym)
            if isinstance(ov, tuple) and len(ov) == 4:
                ssa[res] = ov
            else:
                ssa[res] = (ov, z3.BitVecVal(0, 32), z3.BitVecVal(0, 32), z3.BitVecVal(0, 32))
            return

        if op == Op.GroupNonUniformShuffleXor:
            val = ssa[ops[1]]
            mask = ssa[ops[2]]
            occ = state.shuffle_xor_occ.get(res, 0)
            state.shuffle_xor_occ[res] = occ + 1
            self.trace.subgroup_events.append((inst.opname, (res, val, mask), state.path_cond))
            if (res, occ) in self.env.subgroup_shuffle_xor_overrides:
                ssa[res] = self.env.subgroup_shuffle_xor_overrides[(res, occ)]
            elif res in self.env.subgroup_shuffle_xor_overrides:
                ssa[res] = self.env.subgroup_shuffle_xor_overrides[res]
            else:
                ssa[res] = self._fresh_symbolic_for_type(rty, f"shuffle_xor_{res}_{occ}")
            return

        if op in (Op.GroupNonUniformFAdd, Op.GroupNonUniformIAdd, Op.GroupNonUniformFMax):
            val = ssa[ops[2]]
            self.trace.subgroup_events.append((inst.opname, (res, val), state.path_cond))
            if op == Op.GroupNonUniformFMax and res in self.env.subgroup_fmax_overrides:
                ssa[res] = self.env.subgroup_fmax_overrides[res]
            elif op == Op.GroupNonUniformIAdd and res in self.env.subgroup_iadd_overrides:
                ssa[res] = self.env.subgroup_iadd_overrides[res]
            else:
                ssa[res] = val
            return

        # Cooperative matrix ops
        if op == Op.CooperativeMatrixLengthKHR:
            cm_ty = self.mod.types[ops[0]]
            rows = int(self.const_env[cm_ty.rows_id])
            cols = int(self.const_env[cm_ty.cols_id])
            warp = _try_concrete_int(self.env.subgroup_size) or 32
            ssa[res] = max(1, (rows * cols) // warp)
            return

        if op in (Op.CooperativeMatrixLoadKHR, Op.CooperativeMatrixStoreKHR):
            is_load = op == Op.CooperativeMatrixLoadKHR
            ptr = ssa[ops[0]] if is_load else ssa[ops[0]]
            if not is_load:
                obj = ssa[ops[1]]
                layout = _try_concrete_int(ssa[ops[2]]) or 0
                stride = ssa[ops[3]]
                cm_ty_id = self.mod.inst_by_id[ops[1]].type_id
            else:
                layout = _try_concrete_int(ssa[ops[1]]) or 0
                stride = ssa[ops[2]]
                cm_ty_id = rty
                obj = None
            cm_ty = self.mod.types[cm_ty_id]
            rows = int(self.const_env[cm_ty.rows_id])
            cols = int(self.const_env[cm_ty.cols_id])
            elem_bytes = self.mod.type_byte_size(cm_ty.elem_type, self.const_env)
            arr_len = None
            base_var = self.mod.global_vars.get(ptr.var_id)
            if base_var is not None:
                bty = self.mod.types[base_var.pointee_type_id]
                if bty.kind == "array":
                    arr_len = int(self.const_env[bty.length_id])
            base_idx = ptr.index_path[0] if ptr.index_path else 0
            ev = CoopMatEvent(
                kind="load" if is_load else "store",
                var_name=ptr.var_name,
                storage_class="Workgroup" if ptr.storage_class == StorageClass.Workgroup else "StorageBuffer",
                base_offset=base_idx,
                stride=stride,
                layout=layout,
                rows=rows,
                cols=cols,
                elem_bytes=elem_bytes,
                array_len_elems=arr_len,
                path_cond=state.path_cond,
                word_offset=inst.word_offset,
            )
            self.trace.coopmat_events.append(ev)
            if is_load:
                ew = self.mod.types[cm_ty.elem_type].width
                zero = fsmt.fp16_from_float(0.0) if ew == 16 else fsmt.fp32_from_float(0.0)
                ssa[res] = [zero] * max(1, (rows * cols) // (_try_concrete_int(self.env.subgroup_size) or 32))
            return

        if op == Op.CooperativeMatrixMulAddKHR:
            ssa[res] = ssa[ops[2]]
            return

        raise NotImplementedError(f"Unsupported SPIR-V opcode {inst.opname} (#{op}) at word {inst.word_offset}")

    def _fresh_symbolic_for_type(self, type_id: int, prefix: str) -> Any:
        ty = self.mod.types[type_id]
        if ty.kind == "vector":
            return tuple(self._fresh_symbolic_for_type(ty.elem_type, f"{prefix}_{i}") for i in range(ty.count))
        if ty.kind == "float":
            return z3.FP(prefix, z3.Float16() if ty.width == 16 else z3.Float32())
        if ty.kind == "int":
            return z3.BitVec(prefix, ty.width)
        if ty.kind == "bool":
            return z3.Bool(prefix)
        return z3.BitVec(prefix, 32)

    def _pack_any_to_bv(self, val: Any, src_ty_id: int | None, expected_bits: int) -> z3.BitVecRef:
        if isinstance(val, tuple):
            elem_tid = None
            if src_ty_id is not None and self.mod.types[src_ty_id].kind == "vector":
                elem_tid = self.mod.types[src_ty_id].elem_type
            elem_bits = expected_bits // max(1, len(val))
            parts = [self._pack_any_to_bv(v, elem_tid, elem_bits) for v in val]
            return z3.Concat(*reversed(parts))
        if isinstance(val, z3.FPRef):
            return fsmt.fp16_to_bv16(val) if val.sort() == z3.Float16() else fsmt.fp32_to_bv32(val)
        if isinstance(val, float):
            if expected_bits == 16:
                return fsmt.bv16_from_float(val)
            return z3.BitVecVal(struct.unpack("<I", struct.pack("<f", val))[0], 32)
        return _as_bv(val, expected_bits)

    def _unpack_bv_to_type(self, bv: z3.BitVecRef, dst_ty_id: int) -> Any:
        dst_ty = self.mod.types[dst_ty_id]
        if dst_ty.kind == "vector":
            ebits = self.mod.type_byte_size(dst_ty.elem_type, self.const_env) * 8
            return tuple(
                self._unpack_bv_to_type(z3.Extract((i + 1) * ebits - 1, i * ebits, bv), dst_ty.elem_type)
                for i in range(dst_ty.count)
            )
        if dst_ty.kind == "float":
            return fsmt.bv16_to_fp16(bv) if dst_ty.width == 16 else fsmt.bv32_to_fp32(bv)
        if dst_ty.kind == "int":
            return bv if bv.size() == dst_ty.width else _as_bv(bv, dst_ty.width)
        return bv

    def _conv_int(self, val: Any, width: int, signed: bool) -> Any:
        ci = _try_concrete_int(val)
        if ci is not None:
            mask = (1 << width) - 1
            v = ci & mask
            if signed and (v & (1 << (width - 1))):
                return v - (1 << width)
            return v
        bv = _as_bv(val, val.size() if isinstance(val, z3.BitVecRef) else 32)
        if bv.size() == width:
            return bv
        if bv.size() > width:
            return z3.Extract(width - 1, 0, bv)
        return z3.SignExt(width - bv.size(), bv) if signed else z3.ZeroExt(width - bv.size(), bv)

    def _eval_int_bitcast(self, src: Any, dst_ty: SpvType) -> Any:
        if isinstance(src, (int, z3.BitVecRef)):
            return self._conv_int(src, dst_ty.width, dst_ty.signed)
        return src

    def _eval_int_unop(self, fn_op: Any, rty: int, a: Any) -> Any:
        ty = self.mod.types[rty]
        w = self._int_width(rty)
        if ty.kind == "vector":
            return tuple(fn_op(_as_bv(x, w), w) for x in a)
        return fn_op(_as_bv(a, w), w)

    def _eval_int_binop(self, op: int, rty: int, a: Any, b: Any) -> Any:
        ty = self.mod.types[rty]
        w = self._int_width(rty)

        def scalar(x: Any, y: Any) -> Any:
            cx, cy = _try_concrete_int(x), _try_concrete_int(y)
            mask = (1 << w) - 1
            if cx is not None and cy is not None:
                ux, uy = cx & mask, cy & mask
                if op == Op.IAdd:
                    return (ux + uy) & mask
                if op == Op.ISub:
                    return (ux - uy) & mask
                if op == Op.IMul:
                    return (ux * uy) & mask
                if op == Op.UDiv:
                    return (ux // uy) if uy else 0
                if op == Op.UMod:
                    return (ux % uy) if uy else 0
                if op == Op.BitwiseAnd:
                    return ux & uy
                if op == Op.BitwiseOr:
                    return ux | uy
                if op == Op.BitwiseXor:
                    return ux ^ uy
                if op == Op.ShiftLeftLogical:
                    return (ux << (uy & (w - 1))) & mask
                if op == Op.ShiftRightLogical:
                    return (ux >> (uy & (w - 1))) & mask
                if op == Op.ShiftRightArithmetic:
                    sx = ux - (1 << w) if (ux & (1 << (w - 1))) else ux
                    return (sx >> (uy & (w - 1))) & mask

            bx, by = _as_bv(x, w), _as_bv(y, w)
            if op == Op.IAdd:
                return bx + by
            if op == Op.ISub:
                return bx - by
            if op == Op.IMul:
                return bx * by
            if op == Op.UDiv:
                return z3.UDiv(bx, by)
            if op == Op.SDiv:
                return bx / by
            if op == Op.UMod:
                return z3.URem(bx, by)
            if op == Op.SRem:
                return z3.SRem(bx, by)
            if op == Op.SMod:
                return z3.SMod(bx, by)
            if op == Op.BitwiseAnd:
                return bx & by
            if op == Op.BitwiseOr:
                return bx | by
            if op == Op.BitwiseXor:
                return bx ^ by
            if op == Op.ShiftLeftLogical:
                return bx << by
            if op == Op.ShiftRightLogical:
                return z3.LShR(bx, by)
            if op == Op.ShiftRightArithmetic:
                return bx >> by
            raise NotImplementedError(op)

        if ty.kind == "vector":
            return tuple(scalar(x, y) for x, y in zip(a, b))
        return scalar(a, b)

    def _eval_int_cmp(self, op: int, id0: int, id1: int, a: Any, b: Any) -> Any:
        t0 = self.mod.inst_by_id[id0].type_id if id0 in self.mod.inst_by_id else None
        w = self._int_width(t0) if t0 else 32
        ca, cb = _try_concrete_int(a), _try_concrete_int(b)
        mask = (1 << w) - 1
        if ca is not None and cb is not None:
            ua, ub = ca & mask, cb & mask
            sa = ua - (1 << w) if (ua & (1 << (w - 1))) else ua
            sb = ub - (1 << w) if (ub & (1 << (w - 1))) else ub
            return {
                Op.IEqual: ua == ub,
                Op.INotEqual: ua != ub,
                Op.UGreaterThan: ua > ub,
                Op.UGreaterThanEqual: ua >= ub,
                Op.ULessThan: ua < ub,
                Op.ULessThanEqual: ua <= ub,
                Op.SGreaterThan: sa > sb,
                Op.SGreaterThanEqual: sa >= sb,
                Op.SLessThan: sa < sb,
                Op.SLessThanEqual: sa <= sb,
            }[op]
        ba, bb = _as_bv(a, w), _as_bv(b, w)
        return z3.simplify(
            {
                Op.IEqual: ba == bb,
                Op.INotEqual: ba != bb,
                Op.UGreaterThan: z3.UGT(ba, bb),
                Op.UGreaterThanEqual: z3.UGE(ba, bb),
                Op.ULessThan: z3.ULT(ba, bb),
                Op.ULessThanEqual: z3.ULE(ba, bb),
                Op.SGreaterThan: ba > bb,
                Op.SGreaterThanEqual: ba >= bb,
                Op.SLessThan: ba < bb,
                Op.SLessThanEqual: ba <= bb,
            }[op]
        )

    def _eval_fp_map(self, rty: int, fn_op: Any, a: Any) -> Any:
        ty = self.mod.types[rty]
        w = self._fp_width(rty)
        conv = self._to_fp16 if w == 16 else self._to_fp32
        if ty.kind == "vector":
            return tuple(fn_op(conv(x)) for x in a)
        if ty.kind == "coopmat":
            return [fn_op(conv(x)) for x in a]
        return fn_op(conv(a))

    def _eval_fp_map2(self, rty: int, fn_op: Any, a: Any, b: Any) -> Any:
        ty = self.mod.types[rty]
        w = self._fp_width(rty)
        conv = self._to_fp16 if w == 16 else self._to_fp32
        if ty.kind == "vector":
            return tuple(fn_op(conv(x), conv(y)) for x, y in zip(a, b))
        if ty.kind == "coopmat":
            return [fn_op(conv(x), conv(y)) for x, y in zip(a, b)]
        return fn_op(conv(a), conv(b))

    def _eval_glsl_ext(self, ext_op: int, rty: int, args: list[Any]) -> Any:
        ty = self.mod.types[rty]
        if ext_op == GLSLstd450.UnpackHalf2x16:
            return fsmt.unpack_half2x16(_as_bv(args[0], 32))
        if ext_op == GLSLstd450.PackHalf2x16:
            return fsmt.pack_half2x16_bv(self._to_fp16(args[0][0]), self._to_fp16(args[0][1]))
        if ext_op == GLSLstd450.Fma:
            w = self._fp_width(rty)
            fma_fn = fsmt.fp16_fma if w == 16 else fsmt.fp32_fma
            conv = self._to_fp16 if w == 16 else self._to_fp32
            if ty.kind == "vector":
                return tuple(fma_fn(conv(x), conv(y), conv(z)) for x, y, z in zip(args[0], args[1], args[2]))
            return fma_fn(conv(args[0]), conv(args[1]), conv(args[2]))
        if ext_op == GLSLstd450.FAbs:
            return self._eval_fp_map(rty, z3.fpAbs, args[0])
        if ext_op == GLSLstd450.Round or ext_op == GLSLstd450.RoundEven:
            w = self._fp_width(rty)
            conv = self._to_fp16 if w == 16 else self._to_fp32
            return z3.fpRoundToIntegral(fsmt.rne(), conv(args[0]))
        if ext_op in (GLSLstd450.FMax, GLSLstd450.FMin, GLSLstd450.FClamp):
            def _fp_max_1(x: z3.FPRef, y: z3.FPRef) -> z3.FPRef:
                return z3.If(
                    z3.fpIsNaN(x), y,
                    z3.If(
                        z3.fpIsNaN(y), x,
                        z3.If(z3.fpGT(x, y), x, z3.If(z3.fpLT(x, y), y, z3.If(z3.fpIsPositive(x), x, y))),
                    ),
                )

            def _fp_min_1(x: z3.FPRef, y: z3.FPRef) -> z3.FPRef:
                return z3.If(
                    z3.fpIsNaN(x), y,
                    z3.If(
                        z3.fpIsNaN(y), x,
                        z3.If(z3.fpLT(x, y), x, z3.If(z3.fpGT(x, y), y, z3.If(z3.fpIsNegative(x), x, y))),
                    ),
                )

            if ext_op == GLSLstd450.FMax:
                return self._eval_fp_map2(rty, _fp_max_1, args[0], args[1])
            if ext_op == GLSLstd450.FMin:
                return self._eval_fp_map2(rty, _fp_min_1, args[0], args[1])
            w = self._fp_width(rty)
            conv = self._to_fp16 if w == 16 else self._to_fp32

            def clamp1(x: Any, lo: Any, hi: Any) -> z3.FPRef:
                return _fp_min_1(_fp_max_1(conv(x), conv(lo)), conv(hi))

            if ty.kind == "vector":
                return tuple(clamp1(x, lo, hi) for x, lo, hi in zip(args[0], args[1], args[2]))
            return clamp1(args[0], args[1], args[2])
        if ext_op == GLSLstd450.UMin:
            w = self._int_width(rty)
            a, b = _as_bv(args[0], w), _as_bv(args[1], w)
            return z3.If(z3.ULT(a, b), a, b)
        if ext_op == GLSLstd450.UMax:
            w = self._int_width(rty)
            a, b = _as_bv(args[0], w), _as_bv(args[1], w)
            return z3.If(z3.UGT(a, b), a, b)
        if ext_op == GLSLstd450.SClamp:
            w = self._int_width(rty)
            x, lo, hi = _as_sbv(args[0], w), _as_sbv(args[1], w), _as_sbv(args[2], w)
            return z3.If(x < lo, lo, z3.If(x > hi, hi, x))
        raise NotImplementedError(f"Unsupported GLSL.std.450 ExtInst #{ext_op}")

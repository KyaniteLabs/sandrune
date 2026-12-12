"""
Pure-stdlib SPIR-V binary parser, specialization-constant evaluator,
type-layout resolver, and compiled ALU statistics counter.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Any

from .spv_constants import (
    BRANCH_TERMINATORS,
    BUILTIN_NAMES,
    Decoration,
    GLSLstd450,
    OP_NAMES,
    OPS_WITH_RESULT_ONLY,
    OPS_WITH_TYPE_AND_RESULT,
    Op,
    SPIRV_MAGIC,
    STORAGE_CLASS_NAMES,
)


def _decode_string(words: tuple[int, ...]) -> str:
    raw = struct.pack(f"<{len(words)}I", *words)
    nul = raw.find(b"\x00")
    if nul >= 0:
        raw = raw[:nul]
    return raw.decode("utf-8", errors="replace")


def _mask_n(bits: int) -> int:
    return (1 << bits) - 1


def _to_signed(val: int, bits: int) -> int:
    val &= _mask_n(bits)
    sign = 1 << (bits - 1)
    return val - (1 << bits) if (val & sign) else val


@dataclass(frozen=True)
class SpvInstruction:
    word_offset: int
    opcode: int
    words: tuple[int, ...]
    type_id: int | None = None
    result_id: int | None = None

    @property
    def opname(self) -> str:
        return OP_NAMES.get(self.opcode, f"Op#{self.opcode}")

    @property
    def operands(self) -> tuple[int, ...]:
        if self.type_id is not None and self.result_id is not None:
            return self.words[3:]
        if self.result_id is not None:
            return self.words[2:]
        return self.words[1:]


@dataclass(frozen=True)
class SpvType:
    type_id: int
    kind: str  # void, bool, int, float, vector, matrix, array, runtime_array, struct, pointer, function, coopmat
    width: int = 0
    signed: bool = False
    elem_type: int = 0
    count: int = 0
    length_id: int = 0
    member_types: tuple[int, ...] = ()
    storage_class: int = 0
    pointee_type: int = 0
    return_type: int = 0
    param_types: tuple[int, ...] = ()
    scope_id: int = 0
    rows_id: int = 0
    cols_id: int = 0
    use_id: int = 0


@dataclass(frozen=True)
class SpvConstantDef:
    result_id: int
    type_id: int
    kind: str  # bool, int, float, composite, null, spec_op
    value: Any = None
    constituents: tuple[int, ...] = ()
    sub_opcode: int = 0
    sub_operands: tuple[int, ...] = ()
    is_spec: bool = False


@dataclass(frozen=True)
class SpvVariable:
    var_id: int
    ptr_type_id: int
    pointee_type_id: int
    storage_class: int
    initializer_id: int | None = None


@dataclass
class SpvBlock:
    label_id: int
    phis: list[SpvInstruction] = field(default_factory=list)
    instructions: list[SpvInstruction] = field(default_factory=list)
    merge_inst: SpvInstruction | None = None
    terminator: SpvInstruction | None = None


@dataclass
class SpvFunction:
    func_id: int
    return_type_id: int
    func_type_id: int
    name: str = ""
    params: list[tuple[int, int]] = field(default_factory=list)  # (param_id, type_id)
    local_vars: list[SpvVariable] = field(default_factory=list)
    blocks: list[SpvBlock] = field(default_factory=list)
    block_map: dict[int, SpvBlock] = field(default_factory=dict)


@dataclass
class SpvEntryPoint:
    exec_model: int
    func_id: int
    name: str
    interfaces: tuple[int, ...]


@dataclass
class SpvModule:
    version: int
    generator: int
    bound: int
    capabilities: list[int] = field(default_factory=list)
    extensions: list[str] = field(default_factory=list)
    ext_inst_imports: dict[int, str] = field(default_factory=dict)
    entry_points: list[SpvEntryPoint] = field(default_factory=list)
    local_size: tuple[int, int, int] = (1, 1, 1)
    names: dict[int, str] = field(default_factory=dict)
    member_names: dict[tuple[int, int], str] = field(default_factory=dict)
    decorations: dict[int, dict[int, list[int]]] = field(default_factory=dict)
    member_decorations: dict[tuple[int, int], dict[int, list[int]]] = field(default_factory=dict)
    types: dict[int, SpvType] = field(default_factory=dict)
    constants: dict[int, SpvConstantDef] = field(default_factory=dict)
    global_vars: dict[int, SpvVariable] = field(default_factory=dict)
    functions: dict[int, SpvFunction] = field(default_factory=dict)
    instructions: list[SpvInstruction] = field(default_factory=list)
    inst_by_id: dict[int, SpvInstruction] = field(default_factory=dict)

    def spec_id_map(self) -> dict[int, int]:
        """Return mapping {spec_id: result_id}."""
        out: dict[int, int] = {}
        for tid, decs in self.decorations.items():
            if Decoration.SpecId in decs:
                out[decs[Decoration.SpecId][0]] = tid
        return out

    def spec_id_for_var(self, res_id: int) -> int | None:
        decs = self.decorations.get(res_id)
        if decs and Decoration.SpecId in decs:
            return decs[Decoration.SpecId][0]
        return None

    def get_binding(self, var_id: int) -> int | None:
        decs = self.decorations.get(var_id)
        if decs and Decoration.Binding in decs:
            return decs[Decoration.Binding][0]
        return None

    def get_builtin(self, var_id: int) -> int | None:
        decs = self.decorations.get(var_id)
        if decs and Decoration.BuiltIn in decs:
            return decs[Decoration.BuiltIn][0]
        return None

    def get_builtin_name(self, var_id: int) -> str | None:
        b = self.get_builtin(var_id)
        return BUILTIN_NAMES.get(b) if b is not None else None

    def get_array_stride(self, type_id: int) -> int | None:
        decs = self.decorations.get(type_id)
        if decs and Decoration.ArrayStride in decs:
            return decs[Decoration.ArrayStride][0]
        return None

    def get_member_offset(self, struct_type_id: int, member_idx: int) -> int:
        decs = self.member_decorations.get((struct_type_id, member_idx))
        if decs and Decoration.Offset in decs:
            return decs[Decoration.Offset][0]
        raise KeyError(f"Missing Offset decoration on struct %{struct_type_id} member {member_idx}")

    def type_byte_size(self, type_id: int, const_env: dict[int, Any] | None = None) -> int:
        t = self.types[type_id]
        if t.kind == "bool":
            return 4
        if t.kind in ("int", "float"):
            return t.width // 8
        if t.kind == "vector":
            return t.count * self.type_byte_size(t.elem_type, const_env)
        if t.kind == "matrix":
            return t.count * self.type_byte_size(t.elem_type, const_env)
        if t.kind == "array":
            stride = self.get_array_stride(type_id)
            if const_env is None:
                const_env = self.specialize({})
            length = int(const_env[t.length_id])
            elem_sz = stride if stride is not None else self.type_byte_size(t.elem_type, const_env)
            return length * elem_sz
        if t.kind == "struct":
            if not t.member_types:
                return 0
            last_idx = len(t.member_types) - 1
            last_off = self.get_member_offset(type_id, last_idx)
            last_sz = self.type_byte_size(t.member_types[last_idx], const_env)
            # Round to 16 bytes if block-like or return exact extent; callers use ArrayStride on outer array when present
            return last_off + last_sz
        raise ValueError(f"Cannot compute byte size for type kind {t.kind} (%{type_id})")

    def struct_field_offsets(self, struct_type_id: int) -> list[int]:
        t = self.types[struct_type_id]
        assert t.kind == "struct"
        return [self.get_member_offset(struct_type_id, i) for i in range(len(t.member_types))]

    def specialize(self, spec_values: dict[int, int] | None = None) -> dict[int, Any]:
        """
        Evaluate all OpConstant* and OpSpecConstant* / OpSpecConstantOp nodes
        given a dict mapping SpecId -> concrete integer/bool value.
        Returns {result_id: python_value}.
        """
        spec_values = spec_values or {}
        env: dict[int, Any] = {}

        # Constants appear in topological order in valid SPIR-V.
        for cid, c in self.constants.items():
            ty = self.types[c.type_id]
            spec_id = self.spec_id_for_var(cid) if c.is_spec else None

            if c.kind == "bool":
                if spec_id is not None and spec_id in spec_values:
                    env[cid] = bool(spec_values[spec_id])
                else:
                    env[cid] = bool(c.value)
            elif c.kind == "int":
                if spec_id is not None and spec_id in spec_values:
                    val = int(spec_values[spec_id])
                    env[cid] = _to_signed(val, ty.width) if ty.signed else (val & _mask_n(ty.width))
                else:
                    env[cid] = c.value
            elif c.kind == "float":
                env[cid] = c.value
            elif c.kind == "null":
                env[cid] = self._null_value(c.type_id)
            elif c.kind == "composite":
                env[cid] = tuple(env[el] for el in c.constituents)
            elif c.kind == "spec_op":
                env[cid] = self._eval_spec_op(c.type_id, c.sub_opcode, c.sub_operands, env)

        return env

    def _null_value(self, type_id: int) -> Any:
        t = self.types[type_id]
        if t.kind == "bool":
            return False
        if t.kind == "int":
            return 0
        if t.kind == "float":
            return 0.0
        if t.kind in ("vector", "matrix"):
            return tuple(self._null_value(t.elem_type) for _ in range(t.count))
        if t.kind == "struct":
            return tuple(self._null_value(mt) for mt in t.member_types)
        return 0

    def _eval_spec_op(self, type_id: int, sub_op: int, args: tuple[int, ...], env: dict[int, Any]) -> Any:
        ty = self.types[type_id]
        if sub_op == Op.CompositeExtract:
            cur = env[args[0]]
            for idx in args[1:]:
                cur = cur[idx]
            return cur
        if sub_op == Op.CompositeInsert:
            obj = env[args[0]]
            comp = list(env[args[1]])
            if len(args) == 3:
                comp[args[2]] = obj
            return tuple(comp)
        if sub_op == Op.VectorShuffle:
            v1 = env[args[0]]
            v2 = env[args[1]]
            n1 = len(v1)
            return tuple(v1[idx] if idx < n1 else v2[idx - n1] for idx in args[2:])
        vals = [env[a] for a in args]

        def wrap_int(v: int) -> int:
            return _to_signed(v, ty.width) if ty.signed else (v & _mask_n(ty.width))

        if sub_op == Op.IAdd:
            return wrap_int(vals[0] + vals[1])
        if sub_op == Op.ISub:
            return wrap_int(vals[0] - vals[1])
        if sub_op == Op.IMul:
            return wrap_int(vals[0] * vals[1])
        if sub_op == Op.UDiv:
            a0 = vals[0] & _mask_n(ty.width)
            a1 = vals[1] & _mask_n(ty.width)
            return wrap_int(a0 // a1 if a1 != 0 else 0)
        if sub_op == Op.SDiv:
            a0 = _to_signed(vals[0], ty.width)
            a1 = _to_signed(vals[1], ty.width)
            if a1 == 0:
                return 0
            q = abs(a0) // abs(a1)
            return wrap_int(-q if (a0 < 0) ^ (a1 < 0) else q)
        if sub_op == Op.UMod:
            a0 = vals[0] & _mask_n(ty.width)
            a1 = vals[1] & _mask_n(ty.width)
            return wrap_int(a0 % a1 if a1 != 0 else 0)
        if sub_op == Op.ShiftLeftLogical:
            return wrap_int(vals[0] << vals[1])
        if sub_op == Op.ShiftRightLogical:
            arg_ty = self.types[self.constants[args[0]].type_id] if args[0] in self.constants else ty
            a0 = vals[0] & _mask_n(arg_ty.width)
            return wrap_int(a0 >> vals[1])
        if sub_op == Op.ShiftRightArithmetic:
            return wrap_int(vals[0] >> vals[1])
        if sub_op == Op.BitwiseAnd:
            return wrap_int(vals[0] & vals[1])
        if sub_op == Op.BitwiseOr:
            return wrap_int(vals[0] | vals[1])
        if sub_op == Op.BitwiseXor:
            return wrap_int(vals[0] ^ vals[1])
        if sub_op == Op.Not:
            return wrap_int(~vals[0])
        if sub_op == Op.SNegate:
            return wrap_int(-vals[0])
        if sub_op == Op.UConvert or sub_op == Op.SConvert:
            return wrap_int(vals[0])
        if sub_op == Op.Select:
            return vals[1] if vals[0] else vals[2]
        if sub_op == Op.LogicalNot:
            return not bool(vals[0])
        if sub_op == Op.LogicalAnd:
            return bool(vals[0]) and bool(vals[1])
        if sub_op == Op.LogicalOr:
            return bool(vals[0]) or bool(vals[1])
        if sub_op == Op.IEqual:
            return vals[0] == vals[1]
        if sub_op == Op.INotEqual:
            return vals[0] != vals[1]
        if sub_op in (Op.UGreaterThan, Op.UGreaterThanEqual, Op.ULessThan, Op.ULessThanEqual):
            arg_ty = self.types[self.constants[args[0]].type_id]
            m = _mask_n(arg_ty.width)
            a0, a1 = vals[0] & m, vals[1] & m
            if sub_op == Op.UGreaterThan:
                return a0 > a1
            if sub_op == Op.UGreaterThanEqual:
                return a0 >= a1
            if sub_op == Op.ULessThan:
                return a0 < a1
            return a0 <= a1
        if sub_op in (Op.SGreaterThan, Op.SGreaterThanEqual, Op.SLessThan, Op.SLessThanEqual):
            arg_ty = self.types[self.constants[args[0]].type_id]
            a0, a1 = _to_signed(vals[0], arg_ty.width), _to_signed(vals[1], arg_ty.width)
            if sub_op == Op.SGreaterThan:
                return a0 > a1
            if sub_op == Op.SGreaterThanEqual:
                return a0 >= a1
            if sub_op == Op.SLessThan:
                return a0 < a1
            return a0 <= a1
        raise NotImplementedError(f"Unsupported OpSpecConstantOp sub-opcode {OP_NAMES.get(sub_op, sub_op)}")

    def find_function_by_name(self, prefix: str, exact: bool = False) -> SpvFunction | None:
        for fn in self.functions.values():
            if exact and fn.name == prefix:
                return fn
            if not exact and fn.name.startswith(prefix):
                return fn
        return None

    def entry_function(self, name: str = "main") -> SpvFunction:
        for ep in self.entry_points:
            if ep.name == name:
                return self.functions[ep.func_id]
        raise KeyError(f"Entry point {name!r} not found")

    def workgroup_memory_bytes(self, spec_values: dict[int, int] | None = None) -> tuple[int, dict[str, int]]:
        env = self.specialize(spec_values)
        total = 0
        breakdown: dict[str, int] = {}
        for vid, v in self.global_vars.items():
            if STORAGE_CLASS_NAMES.get(v.storage_class) == "Workgroup":
                sz = self.type_byte_size(v.pointee_type_id, env)
                vname = self.names.get(vid, f"wg_{vid}")
                breakdown[vname] = sz
                total += sz
        return total, breakdown


def _decode_float_constant(width: int, words: tuple[int, ...]) -> float:
    if width == 16:
        raw = struct.pack("<H", words[0] & 0xFFFF)
        return float(struct.unpack("<e", raw)[0])
    if width == 32:
        raw = struct.pack("<I", words[0])
        return float(struct.unpack("<f", raw)[0])
    if width == 64:
        raw = struct.pack("<II", words[0], words[1])
        return float(struct.unpack("<d", raw)[0])
    raise ValueError(f"Unsupported float width {width}")


def parse_spirv_bytes(data: bytes) -> SpvModule:
    """Parse raw SPIR-V binary bytes into a structured SpvModule."""
    if len(data) < 20 or len(data) % 4 != 0:
        raise ValueError(f"Invalid SPIR-V byte length: {len(data)}")
    words = struct.unpack(f"<{len(data) // 4}I", data)
    magic, version, generator, bound, _schema = words[:5]
    if magic != SPIRV_MAGIC:
        raise ValueError(f"Bad SPIR-V magic: 0x{magic:08x}")

    mod = SpvModule(version=version, generator=generator, bound=bound)
    cur_func: SpvFunction | None = None
    cur_block: SpvBlock | None = None
    pending_merge: SpvInstruction | None = None

    pos = 5
    nwords = len(words)
    while pos < nwords:
        first = words[pos]
        wc = first >> 16
        op = first & 0xFFFF
        if wc == 0 or pos + wc > nwords:
            raise ValueError(f"Corrupt instruction at word {pos}: wc={wc}")
        iwords = words[pos : pos + wc]

        type_id = iwords[1] if op in OPS_WITH_TYPE_AND_RESULT and wc >= 3 else None
        result_id = (
            iwords[2]
            if op in OPS_WITH_TYPE_AND_RESULT and wc >= 3
            else (iwords[1] if op in OPS_WITH_RESULT_ONLY and wc >= 2 else None)
        )
        inst = SpvInstruction(word_offset=pos, opcode=op, words=iwords, type_id=type_id, result_id=result_id)
        mod.instructions.append(inst)
        if result_id is not None:
            mod.inst_by_id[result_id] = inst

        if op == Op.Capability:
            mod.capabilities.append(iwords[1])
        elif op == Op.Extension:
            mod.extensions.append(_decode_string(iwords[1:]))
        elif op == Op.ExtInstImport:
            mod.ext_inst_imports[iwords[1]] = _decode_string(iwords[2:])
        elif op == Op.EntryPoint:
            exec_model = iwords[1]
            fid = iwords[2]
            # Name starts at word 3, padded to word boundary with NUL
            raw_bytes = struct.pack(f"<{wc - 3}I", *iwords[3:])
            nul = raw_bytes.find(b"\x00")
            name = raw_bytes[:nul].decode("utf-8", errors="replace")
            name_words = (nul + 4) // 4
            ifaces = iwords[3 + name_words :]
            mod.entry_points.append(SpvEntryPoint(exec_model=exec_model, func_id=fid, name=name, interfaces=ifaces))
        elif op == Op.ExecutionMode:
            if len(iwords) >= 6 and iwords[2] == 17:  # LocalSize = 17
                mod.local_size = (iwords[3], iwords[4], iwords[5])
        elif op == Op.Name:
            mod.names[iwords[1]] = _decode_string(iwords[2:])
        elif op == Op.MemberName:
            mod.member_names[(iwords[1], iwords[2])] = _decode_string(iwords[3:])
        elif op == Op.Decorate:
            target, dec = iwords[1], iwords[2]
            mod.decorations.setdefault(target, {})[dec] = list(iwords[3:])
        elif op == Op.MemberDecorate:
            target, mem, dec = iwords[1], iwords[2], iwords[3]
            mod.member_decorations.setdefault((target, mem), {})[dec] = list(iwords[4:])
        elif op == Op.TypeVoid:
            mod.types[iwords[1]] = SpvType(iwords[1], "void")
        elif op == Op.TypeBool:
            mod.types[iwords[1]] = SpvType(iwords[1], "bool")
        elif op == Op.TypeInt:
            mod.types[iwords[1]] = SpvType(iwords[1], "int", width=iwords[2], signed=bool(iwords[3]))
        elif op == Op.TypeFloat:
            mod.types[iwords[1]] = SpvType(iwords[1], "float", width=iwords[2])
        elif op == Op.TypeVector:
            mod.types[iwords[1]] = SpvType(iwords[1], "vector", elem_type=iwords[2], count=iwords[3])
        elif op == Op.TypeMatrix:
            mod.types[iwords[1]] = SpvType(iwords[1], "matrix", elem_type=iwords[2], count=iwords[3])
        elif op == Op.TypeArray:
            mod.types[iwords[1]] = SpvType(iwords[1], "array", elem_type=iwords[2], length_id=iwords[3])
        elif op == Op.TypeRuntimeArray:
            mod.types[iwords[1]] = SpvType(iwords[1], "runtime_array", elem_type=iwords[2])
        elif op == Op.TypeStruct:
            mod.types[iwords[1]] = SpvType(iwords[1], "struct", member_types=iwords[2:])
        elif op == Op.TypePointer:
            mod.types[iwords[1]] = SpvType(iwords[1], "pointer", storage_class=iwords[2], pointee_type=iwords[3])
        elif op == Op.TypeFunction:
            mod.types[iwords[1]] = SpvType(iwords[1], "function", return_type=iwords[2], param_types=iwords[3:])
        elif op == Op.TypeCooperativeMatrixKHR:
            mod.types[iwords[1]] = SpvType(
                iwords[1],
                "coopmat",
                elem_type=iwords[2],
                scope_id=iwords[3],
                rows_id=iwords[4],
                cols_id=iwords[5],
                use_id=iwords[6],
            )
        elif op in (Op.ConstantTrue, Op.SpecConstantTrue):
            mod.constants[iwords[2]] = SpvConstantDef(iwords[2], iwords[1], "bool", value=True, is_spec=(op == Op.SpecConstantTrue))
        elif op in (Op.ConstantFalse, Op.SpecConstantFalse):
            mod.constants[iwords[2]] = SpvConstantDef(iwords[2], iwords[1], "bool", value=False, is_spec=(op == Op.SpecConstantFalse))
        elif op in (Op.Constant, Op.SpecConstant):
            ty = mod.types[iwords[1]]
            is_spec = op == Op.SpecConstant
            if ty.kind == "int":
                raw_int = iwords[3] if ty.width <= 32 else (iwords[3] | (iwords[4] << 32))
                val = _to_signed(raw_int, ty.width) if ty.signed else (raw_int & _mask_n(ty.width))
                mod.constants[iwords[2]] = SpvConstantDef(iwords[2], iwords[1], "int", value=val, is_spec=is_spec)
            elif ty.kind == "float":
                fval = _decode_float_constant(ty.width, iwords[3:])
                mod.constants[iwords[2]] = SpvConstantDef(iwords[2], iwords[1], "float", value=fval, is_spec=is_spec)
            else:
                mod.constants[iwords[2]] = SpvConstantDef(iwords[2], iwords[1], "int", value=iwords[3], is_spec=is_spec)
        elif op in (Op.ConstantComposite, Op.SpecConstantComposite):
            mod.constants[iwords[2]] = SpvConstantDef(
                iwords[2], iwords[1], "composite", constituents=iwords[3:], is_spec=(op == Op.SpecConstantComposite)
            )
        elif op == Op.ConstantNull:
            mod.constants[iwords[2]] = SpvConstantDef(iwords[2], iwords[1], "null")
        elif op == Op.SpecConstantOp:
            mod.constants[iwords[2]] = SpvConstantDef(
                iwords[2], iwords[1], "spec_op", sub_opcode=iwords[3], sub_operands=iwords[4:], is_spec=True
            )
        elif op == Op.Variable:
            ptr_ty = mod.types[iwords[1]]
            init_id = iwords[4] if wc >= 5 else None
            var = SpvVariable(
                var_id=iwords[2],
                ptr_type_id=iwords[1],
                pointee_type_id=ptr_ty.pointee_type,
                storage_class=iwords[3],
                initializer_id=init_id,
            )
            if cur_func is not None:
                cur_func.local_vars.append(var)
            else:
                mod.global_vars[var.var_id] = var
        elif op == Op.Function:
            cur_func = SpvFunction(
                func_id=iwords[2],
                return_type_id=iwords[1],
                func_type_id=iwords[4],
                name=mod.names.get(iwords[2], ""),
            )
            mod.functions[cur_func.func_id] = cur_func
            cur_block = None
        elif op == Op.FunctionParameter:
            assert cur_func is not None
            cur_func.params.append((iwords[2], iwords[1]))
        elif op == Op.FunctionEnd:
            cur_func = None
            cur_block = None
            pending_merge = None
        elif cur_func is not None:
            if op == Op.Label:
                cur_block = SpvBlock(label_id=iwords[1])
                cur_func.blocks.append(cur_block)
                cur_func.block_map[cur_block.label_id] = cur_block
                pending_merge = None
            elif cur_block is not None:
                if op == Op.Phi:
                    cur_block.phis.append(inst)
                elif op in (Op.SelectionMerge, Op.LoopMerge):
                    pending_merge = inst
                elif op in BRANCH_TERMINATORS:
                    cur_block.merge_inst = pending_merge
                    cur_block.terminator = inst
                    pending_merge = None
                else:
                    cur_block.instructions.append(inst)

        pos += wc

    # Backfill function names if OpName appeared after anything or just in case
    for fid, fn in mod.functions.items():
        if not fn.name and fid in mod.names:
            fn.name = mod.names[fid]

    return mod


def count_spirv_alu_stats(module: SpvModule) -> dict[str, int]:
    """
    Count compiled executable SPIR-V instructions by ALU/memory/conversion category
    across all function bodies in `module`.
    """
    cats = {
        "bitwise": 0,
        "shift": 0,
        "int_add_sub": 0,
        "int_mul": 0,
        "bitcount": 0,
        "i2f_f2i": 0,
        "f16_arith": 0,
        "f32_arith": 0,
        "fma": 0,
        "bitcast": 0,
        "select": 0,
        "mem_load": 0,
        "mem_store": 0,
        "subgroup": 0,
        "coopmat": 0,
        "total_exec_ops": 0,
    }
    exec_ops_start = False
    for inst in module.instructions:
        if inst.opcode == Op.Function:
            exec_ops_start = True
            continue
        if not exec_ops_start:
            continue
        if inst.opcode in (Op.FunctionEnd, Op.Label, Op.Branch, Op.SelectionMerge, Op.LoopMerge, Op.Variable):
            continue
        cats["total_exec_ops"] += 1
        op = inst.opcode
        if op in (Op.BitwiseAnd, Op.BitwiseOr, Op.BitwiseXor, Op.Not):
            cats["bitwise"] += 1
        elif op in (Op.ShiftLeftLogical, Op.ShiftRightLogical, Op.ShiftRightArithmetic, Op.BitFieldUExtract, Op.BitFieldSExtract):
            cats["shift"] += 1
        elif op in (Op.IAdd, Op.ISub, Op.SNegate):
            cats["int_add_sub"] += 1
        elif op in (Op.IMul, Op.UMulExtended, Op.SMulExtended):
            cats["int_mul"] += 1
        elif op == Op.BitCount:
            cats["bitcount"] += 1
        elif op in (Op.ConvertSToF, Op.ConvertUToF, Op.ConvertFToS, Op.ConvertFToU):
            cats["i2f_f2i"] += 1
        elif op == Op.Bitcast:
            cats["bitcast"] += 1
        elif op == Op.Select:
            cats["select"] += 1
        elif op == Op.Load:
            cats["mem_load"] += 1
        elif op == Op.Store:
            cats["mem_store"] += 1
        elif op in (
            Op.GroupNonUniformBallot,
            Op.GroupNonUniformFAdd,
            Op.GroupNonUniformIAdd,
            Op.GroupNonUniformFMax,
            Op.GroupNonUniformElect,
        ):
            cats["subgroup"] += 1
        elif op in (
            Op.CooperativeMatrixLoadKHR,
            Op.CooperativeMatrixStoreKHR,
            Op.CooperativeMatrixMulAddKHR,
            Op.CooperativeMatrixLengthKHR,
        ):
            cats["coopmat"] += 1
        elif op == Op.ExtInst:
            ext_op = inst.words[4]
            if ext_op == GLSLstd450.Fma:
                cats["fma"] += 1
            elif ext_op in (GLSLstd450.UnpackHalf2x16, GLSLstd450.PackHalf2x16):
                cats["bitcast"] += 1
        elif op in (Op.FAdd, Op.FSub, Op.FMul, Op.FNegate, Op.VectorTimesScalar, Op.FDiv):
            ty = module.types.get(inst.type_id) if inst.type_id else None
            is_f16 = False
            if ty is not None:
                if ty.kind == "float" and ty.width == 16:
                    is_f16 = True
                elif ty.kind == "vector":
                    ety = module.types.get(ty.elem_type)
                    if ety and ety.kind == "float" and ety.width == 16:
                        is_f16 = True
            if is_f16:
                cats["f16_arith"] += 1
            else:
                cats["f32_arith"] += 1
    return cats

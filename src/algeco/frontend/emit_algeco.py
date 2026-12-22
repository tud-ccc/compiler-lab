"""The `AlgecoEmitter`: expression tree -> `algeco` operations on tensors.

Emits one operation per node of the tree. Constants become `arith.constant`
tensors at the top of the function, and equal constants share one.
"""

from collections.abc import Sequence

from xdsl.builder import Builder
from xdsl.dialects import arith, func
from xdsl.dialects.builtin import (
    DenseIntOrFPElementsAttr,
    ModuleOp,
    TensorType,
    f32,
)
from xdsl.ir import Block, Operation, Region, SSAValue
from xdsl.rewriter import InsertPoint

from algeco.dialects.algeco import (  # noqa: F401
    AddOp,
    BroadcastOp,
    MatmulOp,
    MaxOp,
    TransposeOp,
)
from algeco.frontend.expr import (
    Add,
    Broadcast,
    Const,
    Expr,
    MatMul,
    Maximum,
    Transpose,
    Var,
)


def tensor_type(shape: Sequence[int]) -> TensorType:
    return TensorType(f32, shape)


class AlgecoEmitter:
    """Emits a `func.func` computing an expression tree with `algeco` ops."""

    def __init__(self):
        self.builder: Builder
        self.entry: Block
        self.last_at_top: Operation | None = None
        self.values: dict[Expr, SSAValue] = {}  # node -> its value
        self.constants: dict[tuple[object, bytes], SSAValue] = {}

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def emit_module(self, name: str, params: Sequence[Var], result: Expr) -> ModuleOp:
        """Emit `func.func @name(params...) -> tensor` computing `result`."""
        arg_types = [tensor_type(p.shape) for p in params]
        result_type = tensor_type(result.shape)
        self.entry = Block(arg_types=arg_types)
        self.builder = Builder(InsertPoint.at_end(self.entry))

        for param, arg in zip(params, self.entry.args, strict=True):
            arg.name_hint = param.name
            self.values[param] = arg

        value = self.emit(result)
        self.builder.insert(func.ReturnOp(value))

        function = func.FuncOp(name, (arg_types, [result_type]), Region(self.entry))
        module = ModuleOp([function])
        module.verify()
        return module

    # ------------------------------------------------------------------
    # Visitor: one method per node type
    # ------------------------------------------------------------------

    def emit(self, node: Expr) -> SSAValue:
        """Emit `node` (once) and return its value."""
        if isinstance(node, Const) and node not in self.values:
            self.values[node] = self.constant(node)
        if node not in self.values:
            visit = getattr(self, f"visit_{type(node).__name__}")
            operands = [self.emit(op) for op in node.operands]
            self.values[node] = visit(node, operands)
        return self.values[node]

    # Task 3 (provided)
    def visit_Transpose(self, node: Transpose, operands: list[SSAValue]) -> SSAValue:
        (operand,) = operands
        return self.builder.insert(TransposeOp(operand, node.permutation)).result

    def visit_Add(self, node: Add, operands: list[SSAValue]) -> SSAValue:
        lhs, rhs = operands
        return self.builder.insert(AddOp(lhs, rhs)).result

    def visit_Maximum(self, node: Maximum, operands: list[SSAValue]) -> SSAValue:
        lhs, rhs = operands
        return self.builder.insert(MaxOp(lhs, rhs)).result

    def visit_MatMul(self, node: MatMul, operands: list[SSAValue]) -> SSAValue:
        lhs, rhs = operands
        return self.builder.insert(MatmulOp(lhs, rhs)).result

    def visit_Broadcast(self, node: Broadcast, operands: list[SSAValue]) -> SSAValue:
        (operand,) = operands
        return self.builder.insert(BroadcastOp(operand, node.shape)).result

    # ------------------------------------------------------------------
    # Constants
    # ------------------------------------------------------------------

    def constant(self, node: Const) -> SSAValue:
        """An `arith.constant` tensor at the top of the function; shared by value."""
        key = (node.shape, node.value.tobytes())
        if key not in self.constants:
            data = DenseIntOrFPElementsAttr.from_list(
                tensor_type(node.shape), node.value.ravel().tolist()
            )
            op = arith.ConstantOp(data)
            op.result.name_hint = node.name or "cst"
            if self.last_at_top is None:
                ip = InsertPoint.at_start(self.entry)
            else:
                ip = InsertPoint.after(self.last_at_top)
            Builder(ip).insert(op)
            self.last_at_top = op
            self.constants[key] = op.result
        return self.constants[key]

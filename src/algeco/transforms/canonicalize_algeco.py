"""Canonicalization patterns of `algeco.max`.

Together with the folder `MaxOp.fold`, they simplify `relu(relu(x))` to
`relu(x)`. `MaxCanonicalization` in the dialect attaches them to `algeco.max`.
"""

from xdsl.dialects.builtin import TensorType  # noqa: F401
from xdsl.ir import OpResult, SSAValue
from xdsl.pattern_rewriter import (
    PatternRewriter,
    RewritePattern,
    op_type_rewrite_pattern,
)

from algeco.dialects.algeco import BroadcastOp, MaxOp  # noqa: F401


def defined_by[T](value: SSAValue, op_type: type[T]) -> T | None:
    """The operation of type `op_type` that defines `value`, or None."""
    if isinstance(value, OpResult) and isinstance(value.op, op_type):
        return value.op
    return None


class ReassociateMax(RewritePattern):
    """max(max(x, a), b) -> max(x, max(a, b)), if a and b are broadcasts.

    The inner `max` must have no other use. Only this order of the operands
    has to match.
    """

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: MaxOp, rewriter: PatternRewriter) -> None:
        inner = defined_by(op.lhs, MaxOp)
        if inner is None or not inner.result.has_one_use():
            return
        x, a, b = inner.lhs, inner.rhs, op.rhs
        if defined_by(a, BroadcastOp) is None or defined_by(b, BroadcastOp) is None:
            return
        new_inner = MaxOp(a, b)
        rewriter.insert_op(new_inner)
        rewriter.replace(op, MaxOp(x, new_inner.result))


class HoistBroadcastOutOfMax(RewritePattern):
    """max(bc(a), bc(b)) -> bc(max(a, b)), if a and b have the same type."""

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: MaxOp, rewriter: PatternRewriter) -> None:
        bc_a, bc_b = defined_by(op.lhs, BroadcastOp), defined_by(op.rhs, BroadcastOp)
        if bc_a is None or bc_b is None or bc_a.input.type != bc_b.input.type:
            return
        small = MaxOp(bc_a.input, bc_b.input)
        rewriter.insert_op(small)
        assert isinstance(op.result.type, TensorType)
        rewriter.replace(op, BroadcastOp(small.result, op.result.type.get_shape()))

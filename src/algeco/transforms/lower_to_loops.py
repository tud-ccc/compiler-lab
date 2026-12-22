"""Task 2, part 2: `algeco-lower-to-loops` turns generic ops on buffers into loops.

Every `algeco.generic` on memrefs becomes a perfect nest of `scf.for` loops,
one per dimension, in order. The result looks like the loops of the Task 1
`LoopEmitter`, so the Task 1 passes apply to it. Generic ops on tensors are
left alone.

    algeco input.mlir -p algeco-lower-to-loops
"""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

from xdsl.context import Context
from xdsl.dialects import arith, builtin, memref, scf  # noqa: F401
from xdsl.dialects.builtin import IndexType, IntegerAttr, MemRefType
from xdsl.ir import Block, Operation, SSAValue
from xdsl.ir.affine import AffineConstantExpr, AffineDimExpr, AffineMap  # noqa: F401
from xdsl.passes import ModulePass
from xdsl.pattern_rewriter import (
    PatternRewriter,
    PatternRewriteWalker,
    RewritePattern,
    op_type_rewrite_pattern,
)
from xdsl.rewriter import InsertPoint

from algeco.dialects.algeco import GenericOp, YieldOp  # noqa: F401

INDEX_NAMES = ("i", "j", "k", "l", "m", "n")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def index_constant(value: int, rewriter: PatternRewriter, at: InsertPoint) -> SSAValue:
    """An `arith.constant` of type index, inserted at `at`."""
    op = arith.ConstantOp(IntegerAttr(value, IndexType()))
    op.result.name_hint = f"c{value}"
    rewriter.insert(op, at)
    return op.result


@contextmanager
def loop_nest(
    sizes: Sequence[int], op: Operation, rewriter: PatternRewriter
) -> Iterator[tuple[list[SSAValue], InsertPoint]]:
    """Perfectly nested `scf.for` loops over `sizes`, inserted before `op`.

    Yields the loop variables and the insertion point at the end of the
    innermost body. The `scf.yield` ops are added when the `with` block ends::

        with loop_nest((8, 256), op, rewriter) as (ivs, at):
            rewriter.insert(memref.LoadOp.get(buffer, ivs), at)

    With no sizes there is no loop, and the insertion point is before `op`.
    """
    before = InsertPoint.before(op)
    bodies: list[Block] = []
    ivs: list[SSAValue] = []
    if sizes:
        zero = index_constant(0, rewriter, before)
        one = index_constant(1, rewriter, before)
        bounds = [index_constant(size, rewriter, before) for size in sizes]
        ip = before
        for d, bound in enumerate(bounds):
            body = Block(arg_types=[IndexType()])
            body.args[0].name_hint = INDEX_NAMES[d] if d < len(INDEX_NAMES) else f"i{d}"
            rewriter.insert(scf.ForOp(zero, bound, one, [], body), ip)
            ip = InsertPoint.at_end(body)
            bodies.append(body)
            ivs.append(body.args[0])
    try:
        yield ivs, InsertPoint.at_end(bodies[-1]) if bodies else before
    finally:
        for body in bodies:
            rewriter.insert(scf.YieldOp(), InsertPoint.at_end(body))


# ---------------------------------------------------------------------------
# The lowering
# ---------------------------------------------------------------------------


def apply_map(
    m: AffineMap, ivs: Sequence[SSAValue], rewriter: PatternRewriter, at: InsertPoint
) -> list[SSAValue]:
    """The indices that map `m` gives for the loop variables `ivs`.

    A dimension result is the loop variable of that dimension, a constant
    result an index constant, inserted at `at`.
    """
    indices = []
    for expr in m.results:
        if isinstance(expr, AffineDimExpr):
            indices.append(ivs[expr.position])
        else:
            assert isinstance(expr, AffineConstantExpr)
            indices.append(index_constant(expr.value, rewriter, at))
    return indices


class LowerGeneric(RewritePattern):
    """algeco.generic on memrefs -> a loop nest (`loop_nest`).

    The innermost loop loads the element of every operand that the body uses,
    runs the body, and stores the yielded value into the output.
    """

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: GenericOp, rewriter: PatternRewriter) -> None:
        if not isinstance(op.output.type, MemRefType):
            return
        block = op.body.block
        operands = [*op.inputs, op.output]
        maps = op.maps()
        with loop_nest(op.loop_sizes(), op, rewriter) as (ivs, at):
            # Load the elements the body uses, and only those.
            for value, m, arg in zip(operands, maps, block.args, strict=True):
                if arg.uses:
                    indices = apply_map(m, ivs, rewriter, at)
                    load = memref.LoadOp.get(value, indices)
                    rewriter.insert(load, at)
                    rewriter.replace_all_uses_with(arg, load.res)
            # The body, then the store of the yielded value.
            yield_op = block.last_op
            assert isinstance(yield_op, YieldOp)
            rewriter.inline_block(block, at)
            indices = apply_map(maps[-1], ivs, rewriter, InsertPoint.before(yield_op))
            rewriter.replace(
                yield_op, memref.StoreOp.get(yield_op.value, op.output, indices)
            )
        rewriter.erase(op)


@dataclass(frozen=True)
class LowerToLoopsPass(ModulePass):
    """Lower every `algeco.generic` on memrefs to `scf.for` loops."""

    name = "algeco-lower-to-loops"

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        PatternRewriteWalker(LowerGeneric(), apply_recursively=False).rewrite_module(op)

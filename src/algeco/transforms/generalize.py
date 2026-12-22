"""Task 2, part 2: `algeco-generalize` turns every named op into an `algeco.generic`.

Each pattern replaces one named op with a generic that computes the same
value, bit for bit. The scalar operations of the bodies come from
`algeco.scalar`, so the patterns work for any element type.

    algeco input.mlir -p algeco-generalize
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from xdsl.context import Context
from xdsl.dialects import builtin, tensor
from xdsl.dialects.builtin import TensorType
from xdsl.ir import Attribute, Block, BlockArgument, Operation, Region, SSAValue
from xdsl.ir.affine import AffineExpr, AffineMap  # noqa: F401
from xdsl.passes import ModulePass
from xdsl.pattern_rewriter import (
    GreedyRewritePatternApplier,
    PatternRewriter,
    PatternRewriteWalker,
    RewritePattern,
    op_type_rewrite_pattern,
)

from algeco import scalar
from algeco.dialects.algeco import (  # noqa: F401
    PARALLEL,
    REDUCTION,
    AddOp,
    BroadcastOp,
    GenericOp,
    MatmulOp,
    MaxOp,
    YieldOp,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def identity(rank: int) -> AffineMap:
    """(d0, ..., dn) -> (d0, ..., dn)"""
    return AffineMap.identity(rank)


def empty(type: TensorType, rewriter: PatternRewriter) -> SSAValue:
    """A `tensor.empty` of `type`, inserted before the matched op."""
    op = tensor.EmptyOp([], type)
    rewriter.insert(op)
    return op.tensor


Emit = Callable[[Operation], Operation]


def body(
    element_type: Attribute,
    num_args: int,
    compute: Callable[[Emit, Sequence[BlockArgument]], SSAValue],
    names: Sequence[str] = (),
) -> Region:
    """The body of a generic, with `num_args` arguments of `element_type`.

    `compute(emit, args)` returns the value to yield. `emit(op)` appends `op`
    to the body and returns it::

        body(f32, 3, lambda emit, args: emit(scalar.add(args[0], args[1])).result)
    """
    block = Block(arg_types=[element_type] * num_args)
    for arg, name in zip(block.args, names, strict=False):
        arg.name_hint = name

    def emit(op: Operation) -> Operation:
        block.add_op(op)
        return op

    block.add_op(YieldOp(compute(emit, block.args)))
    return Region(block)


# ---------------------------------------------------------------------------
# The patterns: one per named op
# ---------------------------------------------------------------------------


class GeneralizeAdd(RewritePattern):
    """algeco.add -> an elementwise algeco.generic."""

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: AddOp, rewriter: PatternRewriter) -> None:
        type = op.result.type
        n = len(type.get_shape())
        generic = GenericOp(
            inputs=[op.lhs, op.rhs],
            output=empty(type, rewriter),
            indexing_maps=[identity(n)] * 3,
            iterator_types=[PARALLEL] * n,
            body=body(
                type.element_type,
                3,
                lambda emit, args: emit(scalar.add(args[0], args[1])).result,
                names=["x", "y", "out"],
            ),
        )
        rewriter.replace(op, generic)


class GeneralizeMax(RewritePattern):
    """algeco.max -> an elementwise algeco.generic."""

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: MaxOp, rewriter: PatternRewriter) -> None:
        type = op.result.type
        n = len(type.get_shape())
        generic = GenericOp(
            inputs=[op.lhs, op.rhs],
            output=empty(type, rewriter),
            indexing_maps=[identity(n)] * 3,
            iterator_types=[PARALLEL] * n,
            body=body(
                type.element_type,
                3,
                lambda emit, args: emit(scalar.maximum(args[0], args[1])).result,
                names=["x", "y", "out"],
            ),
        )
        rewriter.replace(op, generic)


class GeneralizeMatmul(RewritePattern):
    """algeco.matmul -> a fill with zero, then the product into it.

    The fill writes into a `tensor.empty`, and its body defines the zero
    itself. The product has the iteration space (i, j, k), with k the
    reduction, and its body computes `acc + a * b`, like the loops of Task 1.
    """

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: MatmulOp, rewriter: PatternRewriter) -> None:
        type = op.result.type
        element = type.element_type
        fill = GenericOp(
            inputs=[],
            output=empty(type, rewriter),
            indexing_maps=[identity(2)],
            iterator_types=[PARALLEL, PARALLEL],
            body=body(element, 1, lambda emit, args: emit(scalar.zero(element)).result),
        )
        rewriter.insert(fill)

        def multiply_add(emit, args):
            a, b, acc = args
            product = emit(scalar.mul(a, b)).result
            return emit(scalar.add(acc, product)).result

        i, j, k = (AffineExpr.dimension(d) for d in range(3))
        generic = GenericOp(
            inputs=[op.lhs, op.rhs],
            output=fill.result,
            indexing_maps=[
                AffineMap(3, 0, (i, k)),
                AffineMap(3, 0, (k, j)),
                AffineMap(3, 0, (i, j)),
            ],
            iterator_types=[PARALLEL, PARALLEL, REDUCTION],
            body=body(element, 3, multiply_add, names=["a", "b", "acc"]),
        )
        rewriter.replace(op, generic)


def broadcast_map(source: Sequence[int], target: Sequence[int]) -> AffineMap:
    """The input map of a broadcast from shape `source` to shape `target`.

    The map goes from the dimensions of `target` to indices of `source`.
    Shapes are aligned from the right. A dimension of `source` of size 1 that
    is repeated reads index 0; the others read their target dimension::

        (256,)   -> (8, 256):  (i, j) -> (j)
        ()       -> (8, 256):  (i, j) -> ()
        (8, 1)   -> (8, 256):  (i, j) -> (i, 0)
        (1,)     -> (1,):      (i) -> (i)
    """
    offset = len(target) - len(source)
    results = [
        AffineExpr.constant(0)
        if size == 1 and target[offset + d] != 1
        else AffineExpr.dimension(offset + d)
        for d, size in enumerate(source)
    ]
    return AffineMap(len(target), 0, tuple(results))


class GeneralizeBroadcast(RewritePattern):
    """algeco.broadcast -> a copying generic, with `broadcast_map` as input map."""

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: BroadcastOp, rewriter: PatternRewriter) -> None:
        type = op.result.type
        source, target = op.input.type.get_shape(), type.get_shape()
        generic = GenericOp(
            inputs=[op.input],
            output=empty(type, rewriter),
            indexing_maps=[broadcast_map(source, target), identity(len(target))],
            iterator_types=[PARALLEL] * len(target),
            body=body(type.element_type, 2, lambda emit, args: args[0]),
        )
        rewriter.replace(op, generic)


@dataclass(frozen=True)
class GeneralizePass(ModulePass):
    """Replace every named `algeco` op with an `algeco.generic`."""

    name = "algeco-generalize"

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        from algeco.transforms.transposes import GeneralizeTranspose  # Task 3

        PatternRewriteWalker(
            GreedyRewritePatternApplier(
                [
                    GeneralizeAdd(),
                    GeneralizeMax(),
                    GeneralizeMatmul(),
                    GeneralizeBroadcast(),
                    GeneralizeTranspose(),
                ]
            ),
            apply_recursively=False,
        ).rewrite_module(op)

"""Task 2, part 4: `algeco-fuse`, fusion of generic ops on tensors.

Two rewrites merge a generic with the producer of one of its inputs, so the
tensor between them never needs a buffer: bias folding, then elementwise
fusion. `dce` removes what they leave unused::

    algeco input.mlir -p algeco-generalize,algeco-fuse,dce
"""

from dataclasses import dataclass

from xdsl.context import Context
from xdsl.dialects import builtin
from xdsl.ir import SSAValue
from xdsl.ir.affine import AffineMap
from xdsl.passes import ModulePass
from xdsl.pattern_rewriter import (
    PatternRewriter,
    PatternRewriteWalker,
    RewritePattern,
    op_type_rewrite_pattern,
)
from xdsl.rewriter import InsertPoint  # noqa: F401

from algeco import scalar  # noqa: F401
from algeco.dialects.algeco import PARALLEL, GenericOp, YieldOp
from algeco.transforms.canonicalize_algeco import defined_by

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def all_parallel(op: GenericOp) -> bool:
    return all(t == PARALLEL for t in op.iterators())


def yielded(op: GenericOp) -> SSAValue:
    """The value that the body of `op` yields."""
    yield_op = op.body.block.last_op
    assert isinstance(yield_op, YieldOp)
    return yield_op.value


def reads_output(op: GenericOp) -> bool:
    """Does the body of `op` use the previous value of its output element?"""
    return bool(op.body.block.args[-1].uses)


# ---------------------------------------------------------------------------
# Elementwise fusion
# ---------------------------------------------------------------------------


def can_fuse(producer: GenericOp, consumer: GenericOp) -> bool:
    """May `producer` be fused into `consumer`, which reads its result?

    - both are all-parallel: every element is computed once, on its own
    - the producer's result has no other use, and the consumer reads it as an
      input, not as its `outs`
    - the producer doesn't read its output (the fused op has no place for it)
    """
    return (
        all_parallel(producer)
        and all_parallel(consumer)
        and producer.result.has_one_use()
        and producer.result in consumer.inputs
        and not reads_output(producer)
    )


def fused_map(m: AffineMap, producer_out: AffineMap, c: AffineMap) -> AffineMap:
    """The map `m ∘ o⁻¹ ∘ c` of a producer's input in the fused op.

    `m` is the input's map in the producer, `producer_out` the producer's
    output map `o`, and `c` the consumer's map for the producer's result.
    """
    inverse = producer_out.inverse_permutation()
    assert inverse is not None
    return m.compose(inverse).compose(c)


class FuseElementwise(RewritePattern):
    """Fuse the producer of an input into a generic, where `can_fuse` allows it."""

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: GenericOp, rewriter: PatternRewriter) -> None:
        for index, value in enumerate(op.inputs):
            producer = defined_by(value, GenericOp)
            if producer is not None and can_fuse(producer, op):
                self.fuse(producer, op, index, rewriter)
                return

    def fuse(
        self,
        producer: GenericOp,
        consumer: GenericOp,
        index: int,
        rewriter: PatternRewriter,
    ) -> None:
        """Replace `consumer` with the fused generic, and erase `producer`.

        Input number `index` of the consumer is the result of `producer`. In the
        fused op, the producer's inputs take its place (with the maps from
        `fused_map`), and the body computes the producer's body first, using its
        yielded value instead of that input.
        """
        maps = consumer.maps()
        producer_maps = producer.maps()
        new_maps = [
            fused_map(m, producer_maps[-1], maps[index]) for m in producer_maps[:-1]
        ]

        # The body: the producer's arguments take the place of its result.
        block = consumer.body.block
        producer_block = producer.body.block
        result_arg = block.args[index]
        new_args = [
            block.insert_arg(arg.type, index + n)
            for n, arg in enumerate(producer_block.args[:-1])
        ]
        producer_yield = producer_block.last_op
        assert isinstance(producer_yield, YieldOp)
        # (the producer's output argument is unused: any value will do)
        rewriter.inline_block(
            producer_block, InsertPoint.at_start(block), [*new_args, result_arg]
        )
        result_arg.replace_all_uses_with(producer_yield.value)
        rewriter.erase(producer_yield)
        block.erase_arg(result_arg)

        fused = GenericOp(
            inputs=[
                *consumer.inputs[:index],
                *producer.inputs,
                *consumer.inputs[index + 1 :],
            ],
            output=consumer.output,
            indexing_maps=[*maps[:index], *new_maps, *maps[index + 1 :]],
            iterator_types=consumer.iterators(),
            body=consumer.detach_region(consumer.body),
        )
        rewriter.replace(consumer, fused)
        rewriter.erase(producer)


# ---------------------------------------------------------------------------
# Bias folding
# ---------------------------------------------------------------------------


def is_zero_fill(op: GenericOp) -> bool:
    """Does `op` write zero to every element: no inputs, and a body that yields
    a constant zero?
    """
    return not op.inputs and scalar.is_zero(yielded(op))


def is_sum(op: GenericOp) -> bool:
    """Does the body of `op` yield `acc + v` or `v + acc`?

    `acc` is the previous value of the output element, and must not be used
    anywhere else.
    """
    acc = op.body.block.args[-1]
    add = yielded(op).owner
    return scalar.is_add(add) and acc in add.operands and acc.has_one_use()


def is_elementwise_add(op: GenericOp) -> bool:
    """Is `op` the elementwise sum of its two inputs: all-parallel, identity
    maps, and a body that yields the sum of the two input arguments?
    """
    if len(op.inputs) != 2 or not all_parallel(op):
        return False
    if any(m != AffineMap.identity(m.num_dims) for m in op.maps()):
        return False
    x, y, _ = op.body.block.args
    add = yielded(op).owner
    return scalar.is_add(add) and set(add.operands) == {x, y}


class FoldBias(RewritePattern):
    """add(sum from zero, t) -> sum from t.

    `op` is an elementwise add. One of its inputs is the result of a sum
    (`is_sum`) whose `outs` is a zero fill, and has no other use. Replace the
    add with the same sum, with `t` as its `outs`, and erase the old sum. The
    new sum goes where the add is, since `t` may be defined after the old sum.
    """

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: GenericOp, rewriter: PatternRewriter) -> None:
        if not is_elementwise_add(op):
            return
        for value, other in (op.inputs, reversed(op.inputs)):
            total = defined_by(value, GenericOp)
            if total is None or not is_sum(total) or not value.has_one_use():
                continue
            fill = defined_by(total.output, GenericOp)
            if fill is None or not is_zero_fill(fill):
                continue
            folded = GenericOp(
                inputs=total.inputs,
                output=other,
                indexing_maps=total.maps(),
                iterator_types=total.iterators(),
                body=total.detach_region(total.body),
            )
            rewriter.replace(op, folded)
            rewriter.erase(total)
            return


@dataclass(frozen=True)
class FuseGenericPass(ModulePass):
    """Bias folding, then elementwise fusion, each until nothing changes."""

    name = "algeco-fuse"

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        PatternRewriteWalker(FoldBias()).rewrite_module(op)
        PatternRewriteWalker(FuseElementwise()).rewrite_module(op)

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
    return False


def fused_map(m: AffineMap, producer_out: AffineMap, c: AffineMap) -> AffineMap:
    """The map `m ∘ o⁻¹ ∘ c` of a producer's input in the fused op.

    `m` is the input's map in the producer, `producer_out` the producer's
    output map `o`, and `c` the consumer's map for the producer's result.
    """
    raise NotImplementedError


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
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Bias folding
# ---------------------------------------------------------------------------


def is_zero_fill(op: GenericOp) -> bool:
    """Does `op` write zero to every element: no inputs, and a body that yields
    a constant zero?
    """
    raise NotImplementedError


def is_sum(op: GenericOp) -> bool:
    """Does the body of `op` yield `acc + v` or `v + acc`?

    `acc` is the previous value of the output element, and must not be used
    anywhere else.
    """
    raise NotImplementedError


def is_elementwise_add(op: GenericOp) -> bool:
    """Is `op` the elementwise sum of its two inputs: all-parallel, identity
    maps, and a body that yields the sum of the two input arguments?
    """
    raise NotImplementedError


class FoldBias(RewritePattern):
    """add(sum from zero, t) -> sum from t.

    `op` is an elementwise add. One of its inputs is the result of a sum
    (`is_sum`) whose `outs` is a zero fill, and has no other use. Replace the
    add with the same sum, with `t` as its `outs`, and erase the old sum. The
    new sum goes where the add is, since `t` may be defined after the old sum.
    """

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: GenericOp, rewriter: PatternRewriter) -> None:
        return


@dataclass(frozen=True)
class FuseGenericPass(ModulePass):
    """Bias folding, then elementwise fusion, each until nothing changes."""

    name = "algeco-fuse"

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        PatternRewriteWalker(FoldBias()).rewrite_module(op)
        PatternRewriteWalker(FuseElementwise()).rewrite_module(op)

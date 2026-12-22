"""Task 3, part 1: `algeco-fuse-copies`, fusion of copies into their consumers.

A *copy* is a generic that only moves elements: a broadcast, a transpose, or
both. Fusing one into a generic that reads its result composes the copy's map
into the consumer's, and the copied tensor is never built. Unlike the
elementwise fusion of Task 2, this is always possible:

- into any consumer, also a reduction: a copy computes nothing, so running its
  body in every iteration of the consumer costs no more than reading its result
- with several uses: each consumer gets its own copy (a clone), fused into it

After this pass and `dce`, no copy is left between two generics: every generic
reads the tensors that really exist, through its maps. This is the input the
layout pass (part 2) needs::

    algeco input.mlir -p algeco-generalize,algeco-fuse,algeco-fuse-copies,dce
"""

from dataclasses import dataclass

from xdsl.context import Context
from xdsl.dialects import builtin
from xdsl.ir import BlockArgument  # noqa: F401
from xdsl.passes import ModulePass
from xdsl.pattern_rewriter import (
    PatternRewriter,
    PatternRewriteWalker,
    RewritePattern,
    op_type_rewrite_pattern,
)
from xdsl.rewriter import InsertPoint  # noqa: F401

from algeco.dialects.algeco import GenericOp
from algeco.transforms.canonicalize_algeco import defined_by  # noqa: F401
from algeco.transforms.fuse_generic import (  # noqa: F401
    FuseElementwise,
    all_parallel,
    reads_output,
    yielded,
)


def is_copy(op: GenericOp) -> bool:
    """Does `op` only copy elements of its input?

    It is all-parallel, has exactly one input, its body consists of the
    `algeco.yield` alone, and it yields the input's element (the first block
    argument).
    """
    raise NotImplementedError


def can_fuse_copy(producer: GenericOp, consumer: GenericOp) -> bool:
    """May `producer` be fused into `consumer` as a copy?

    True if `producer` is a copy (`is_copy`) and one of the *inputs* of
    `consumer` is its result (not the `outs`: a broadcast used as initial
    value stays). Nothing else matters: the consumer may be a reduction,
    and the copy may have other uses.
    """
    raise NotImplementedError


class FuseCopy(RewritePattern):
    """Fuse a copy that produces an input of a generic into the generic.

    For the first input of `op` that `can_fuse_copy` allows, give `op` its
    own copy and fuse that one:

    1. clone the producer (`producer.clone()`) and insert the clone before
       `op` (`rewriter.insert` inserts before the matched op by default);
    2. let input number `index` of `op` read the clone instead
       (`op.operands[index] = ...`);
    3. fuse the clone into `op` with `FuseElementwise().fuse` from Task 2,
       which erases it.

    The original copy is untouched, so its other uses still see it; `dce`
    removes it once no use is left.
    """

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: GenericOp, rewriter: PatternRewriter) -> None:
        return


@dataclass(frozen=True)
class FuseCopiesPass(ModulePass):
    """Fuse every copy into the generics that read it (`FuseCopy`)."""

    name = "algeco-fuse-copies"

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        PatternRewriteWalker(FuseCopy()).rewrite_module(op)

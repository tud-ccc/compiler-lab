"""`algeco-to-linalg`: every `algeco.generic` becomes the same `linalg.generic`.

A test oracle, not part of the pipeline. Upstream `mlir-opt` can then verify
our ops and lower them, to compare with `algeco-lower-to-loops`::

    algeco input.mlir -p algeco-to-linalg | mlir-opt --convert-linalg-to-loops

Your own code may not import `xdsl.dialects.linalg` (see the ground rules).
"""

from dataclasses import dataclass

from xdsl.context import Context
from xdsl.dialects import builtin
from xdsl.dialects.linalg import ops as linalg
from xdsl.dialects.linalg.attrs import IteratorType, IteratorTypeAttr
from xdsl.passes import ModulePass
from xdsl.pattern_rewriter import (
    PatternRewriter,
    PatternRewriteWalker,
    RewritePattern,
    op_type_rewrite_pattern,
)

from algeco.dialects.algeco import GenericOp, YieldOp


class GenericToLinalg(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: GenericOp, rewriter: PatternRewriter) -> None:
        body = rewriter.move_region_contents_to_new_regions(op.body)
        yield_op = body.block.last_op
        assert isinstance(yield_op, YieldOp)
        rewriter.replace(yield_op, linalg.YieldOp(yield_op.value))
        rewriter.replace(
            op,
            linalg.GenericOp(
                inputs=list(op.inputs),
                outputs=[op.output],
                body=body,
                indexing_maps=list(op.indexing_maps),
                iterator_types=[
                    IteratorTypeAttr(IteratorType(t)) for t in op.iterators()
                ],
                result_types=[r.type for r in op.results],
            ),
        )


@dataclass(frozen=True)
class AlgecoToLinalgPass(ModulePass):
    name = "algeco-to-linalg"

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        PatternRewriteWalker(GenericToLinalg(), apply_recursively=False).rewrite_module(
            op
        )

"""Task 3, part 1: the transpose.

`algeco.transpose` (defined in `dialects/algeco.py`) reorders the dimensions of
a tensor. This file has what the compiler does with it:

- `ComposeTransposes`, a canonicalization: two transposes in a row are one
- `GeneralizeTranspose`, part of `algeco-generalize`: a transpose is a copying
  generic whose input map is a permutation
- `fold_transpose`, and the pass `algeco-fold-constants` that uses it: the
  transpose of a constant is computed at compile time

Folding is a pass of its own, not a canonicalization: storing a constant
transposed decides its layout, and the layout pass (part 2) must decide first::

    algeco input.mlir -p canonicalize,algeco-fold-constants
"""

from collections.abc import Sequence
from dataclasses import dataclass

from xdsl.context import Context
from xdsl.dialects import arith, builtin
from xdsl.dialects.builtin import DenseIntOrFPElementsAttr, TensorType
from xdsl.ir import Attribute
from xdsl.ir.affine import AffineExpr, AffineMap  # noqa: F401
from xdsl.passes import ModulePass
from xdsl.pattern_rewriter import (
    PatternRewriter,
    PatternRewriteWalker,
    RewritePattern,
    op_type_rewrite_pattern,
)

from algeco.dialects.algeco import PARALLEL, GenericOp, TransposeOp  # noqa: F401
from algeco.scalar import constant_value  # noqa: F401
from algeco.transforms.canonicalize_algeco import defined_by  # noqa: F401
from algeco.transforms.generalize import body, empty, identity  # noqa: F401

# ---------------------------------------------------------------------------
# Permutations
# ---------------------------------------------------------------------------


def compose(p: Sequence[int], q: Sequence[int]) -> tuple[int, ...]:
    """The permutation of `transpose(transpose(x, p), q)` as one transpose of `x`.

    Dimension `r` of the result is dimension `q[r]` of the inner transpose,
    which is dimension `p[q[r]]` of `x`::

        compose((1, 0), (1, 0)) == (0, 1)
        compose((1, 2, 0), (2, 0, 1)) == (0, 1, 2)
    """
    raise NotImplementedError


def transpose_map(permutation: Sequence[int]) -> AffineMap:
    """The input map of a transpose, as a generic with the result's dimensions.

    The iteration space is the result: `(d0, ..., dn)` is the element
    `result[d0, ..., dn]`. The map gives the element of the input it copies:
    dimension `permutation[r]` of the input is `dr`::

        (1, 0):     (d0, d1) -> (d1, d0)
        (1, 2, 0):  (d0, d1, d2) -> (d2, d0, d1)
    """
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Rewrites
# ---------------------------------------------------------------------------


class ComposeTransposes(RewritePattern):
    """transpose(transpose(x, p), q) -> transpose(x, compose(p, q)).

    Exact, so a canonicalization. If the composed permutation is the identity,
    the folder of `algeco.transpose` then removes the transpose. The inner
    transpose may have other uses: it stays for them.
    """

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: TransposeOp, rewriter: PatternRewriter) -> None:
        return


class GeneralizeTranspose(RewritePattern):
    """algeco.transpose -> a copying generic, with `transpose_map` as input map.

    Like the broadcast: all-parallel over the dimensions of the result, the
    output map is the identity, and the body yields the input element.
    """

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: TransposeOp, rewriter: PatternRewriter) -> None:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Constant folding
# ---------------------------------------------------------------------------


def fold_transpose(op: TransposeOp) -> Sequence[Attribute] | None:
    """`TransposeOp.fold_constants`: the transposed constant, or None.

    If the input of `op` is an `arith.constant` (`constant_value`), return a
    list with one `DenseIntOrFPElementsAttr` of the result type that holds the
    transposed values (as `MaxOp.fold_constants` in Task 2). Otherwise None.

    You can use NumPy's `transpose` function on the constant value of the input.
    `from_list` wants a flat list in row-major order: `array.ravel().tolist()`.
    """
    return None


class FoldConstants(RewritePattern):
    """Replace an op whose `fold_constants` returns a constant with that constant.

    The new constant is named after the old one, e.g. `%w1` -> `%w1_t`.
    """

    def match_and_rewrite(self, op, rewriter: PatternRewriter) -> None:
        if not isinstance(op, TransposeOp):
            return
        folded = op.fold_constants()
        if not folded:
            return
        (value,) = folded
        assert isinstance(value, DenseIntOrFPElementsAttr)
        assert isinstance(op.result.type, TensorType)
        constant = arith.ConstantOp(value)
        constant.result.name_hint = f"{op.input.name_hint or 'cst'}_t"
        rewriter.replace(op, constant)


@dataclass(frozen=True)
class FoldConstantsPass(ModulePass):
    """Compute transposes of constants at compile time (`fold_transpose`)."""

    name = "algeco-fold-constants"

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        PatternRewriteWalker(FoldConstants()).rewrite_module(op)

"""Task 3, part 2: `algeco-layout`, loop order and layout of every generic.

For every generic on tensors, the pass chooses two things together:

- a **loop order**: a permutation of its dimensions. The lowering emits the
  loops in the order of the dimensions, so this is interchange, on tensors.
- a **layout** for each input that is a constant: a permutation of the
  constant's dimensions. A relayout inserts an `algeco.transpose` of the
  constant and composes the permutation into the input's map; after this
  pass, `algeco-fold-constants` computes the transpose at compile time.

Run it after `algeco-fuse-copies` (part 1), so that every generic reads the
tensors that really exist, and fold afterwards::

    algeco input.mlir -p 'algeco-generalize,algeco-fuse,algeco-fuse-copies,dce,
                          algeco-layout,algeco-fold-constants'   (on one line)

The choice comes from a cost model (`layout_cost`), unless a pass option
forces it for one generic (counted from 0 in the order of the function)::

    'algeco-layout{generic=3 order=0,2,1}'                     # interchange only
    'algeco-layout{generic=3 order=0,2,1 operand=1 permutation=1,0}'

A forced choice is still checked: one that isn't legal leaves the IR as it is.

Legality. On tensors, every generic may run its iterations in any order: it
writes only its output, each parallel iteration its own element. The pass
only considers orders that keep the reduction dimensions in their relative
order: then each sum adds up its terms in the same order as before, and the
result stays bit-identical.
"""

import itertools
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from xdsl.context import Context
from xdsl.dialects import builtin
from xdsl.dialects.builtin import TensorType
from xdsl.ir.affine import AffineDimExpr, AffineExpr, AffineMap  # noqa: F401
from xdsl.passes import ModulePass
from xdsl.pattern_rewriter import (
    PatternRewriter,
    PatternRewriteWalker,
    RewritePattern,
    op_type_rewrite_pattern,
)

from algeco.dialects.algeco import REDUCTION, GenericOp, TransposeOp  # noqa: F401
from algeco.scalar import constant_value
from algeco.transforms.interchange import (  # the cost model of Task 1
    Access,
    cache_lines_per_iteration,  # noqa: F401
)

# ---------------------------------------------------------------------------
# The choice
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Layout:
    """A loop order and input layouts for one generic.

    `order[p]` is the dimension of the generic that becomes loop `p` (from the
    outside in), as for interchange in Task 1. `permutations[n]` is the
    permutation to transpose input `n` with, or None to keep it as it is.
    """

    order: tuple[int, ...]
    permutations: tuple[tuple[int, ...] | None, ...]

    def changes_nothing(self) -> bool:
        return self.order == tuple(range(len(self.order))) and all(
            p is None or p == tuple(range(len(p))) for p in self.permutations
        )


def is_legal(op: GenericOp, layout: Layout) -> bool:
    """Is `layout` a valid choice for `op`?

    The order is a permutation of the dimensions that keeps the reduction
    dimensions in their relative order, there is one entry per input, and each
    permutation is one of the dimensions of its input.
    """
    n = len(op.iterators())
    if sorted(layout.order) != list(range(n)):
        return False
    reductions = [d for d in layout.order if op.iterators()[d] == REDUCTION]
    if reductions != sorted(reductions):
        return False
    if len(layout.permutations) != len(op.inputs):
        return False
    for value, permutation in zip(op.inputs, layout.permutations, strict=True):
        assert isinstance(value.type, TensorType)
        rank = len(value.type.get_shape())
        if permutation is not None and sorted(permutation) != list(range(rank)):
            return False
    return True


def candidates(op: GenericOp) -> Iterator[Layout]:
    """Every legal choice for `op`, the one that changes nothing first.

    All orders that keep the reductions in order, combined with all layouts of
    the inputs that are constants. Other inputs keep their layout: transposing
    them would cost a copy at run time.
    """
    n = len(op.iterators())
    layouts = []
    for value in op.inputs:
        rank = len(value.type.get_shape())
        if constant_value(value) is None:
            layouts.append([None])
            continue
        identity = tuple(range(rank))  # the same as None
        others = [p for p in itertools.permutations(range(rank)) if p != identity]
        layouts.append([None, *others])
    for order in itertools.permutations(range(n)):
        for permutations in itertools.product(*layouts):
            layout = Layout(order, tuple(permutations))
            if is_legal(op, layout):
                yield layout


def accesses(maps: Sequence[AffineMap]) -> list[Access]:
    """The maps of a generic as accesses for the cost model of Task 1.

    Operand number `n` is buffer `n`; the last map is the output, the only one
    written. A dimension result is that loop, a constant result None.
    """
    return [
        Access(
            n,
            tuple(
                e.position if isinstance(e, AffineDimExpr) else None for e in m.results
            ),
            n == len(maps) - 1,
        )
        for n, m in enumerate(maps)
    ]


# ---------------------------------------------------------------------------
# Maps
# ---------------------------------------------------------------------------


def permuted_map(m: AffineMap, order: Sequence[int]) -> AffineMap:
    """`m` in the iteration space with the dimensions in `order`.

    New dimension `p` is old dimension `order[p]`, so every old `dq` becomes
    the new dimension at the position of `q` in `order`::

        (i, j, k) -> (k, j)  with order (0, 2, 1):  (d0, d1, d2) -> (d1, d2)
        (i, j, k) -> (k, i)  with order (2, 0, 1):  (d0, d1, d2) -> (d0, d1)

    In the second example, the new loops are k, i, j: k is new d0, i new d1.
    """
    raise NotImplementedError


def transposed_map(m: AffineMap, permutation: Sequence[int]) -> AffineMap:
    """The map of an input after it is replaced by `transpose(input, permutation)`.

    Dimension `r` of the transposed input is dimension `permutation[r]` of the
    old one, so result `r` of the new map is result `permutation[r]` of `m`::

        (i, j, k) -> (j, k)  with permutation (1, 0):  (i, j, k) -> (k, j)
    """
    raise NotImplementedError


# ---------------------------------------------------------------------------
# The cost model
# ---------------------------------------------------------------------------


def layout_cost(
    maps: Sequence[AffineMap],
    iterators: Sequence[str],
    sizes: Sequence[int],
    innermost: int,
) -> tuple[int, bool, float]:
    """The cost of running dimension `innermost` innermost; smaller is better.

    `maps` are the maps after the relayout, inputs first, then the output.
    `sizes` are the sizes of the dimensions of the iteration space, not of a
    buffer: `sizes[d]` is the trip count of the loop of dimension `d`, as
    `op.loop_sizes()` returns them. For a matmul `(i, j, k)` of a 64x64 by a
    64x256 matrix, it is `(64, 256, 64)`. The cost is compared as a tuple, so
    the first entry decides, the next ones only break ties:

    1. the number of operands whose map uses `innermost` in a result other
       than the last one, or in the last result together with something else:
       they jump through memory in the innermost loop
    2. whether `innermost` is a reduction: then every iteration of the
       innermost loop adds to the same element, a chain of dependent additions
    3. the cache lines per iteration of the innermost loop, from the cost model
       of Task 1 (`cache_lines_per_iteration` on `accesses(maps)`, with
       `sizes` as the trip counts)
    """
    raise NotImplementedError


def choose_layout(op: GenericOp) -> Layout:
    """The cheapest of the `candidates` of `op`, by `layout_cost`.

    For each candidate, transpose the maps of the inputs it relayouts
    (`transposed_map`; the dimensions are still those of `op`), and take the
    cost of its innermost dimension, `order[-1]` (`op.loop_sizes()` gives the
    size of each dimension). Of candidates with the same cost, take the first
    in the order of `candidates`.
    """
    raise NotImplementedError


# ---------------------------------------------------------------------------
# The rewrite
# ---------------------------------------------------------------------------


def apply_layout(op: GenericOp, layout: Layout, rewriter: PatternRewriter) -> None:
    """Replace `op` with the same generic in `layout`.

    For each input with a permutation, insert `TransposeOp(input, permutation)`
    before `op`, and read its result through `transposed_map`. Then permute the
    dimensions of all maps (`permuted_map`) and of the iterator types: the new
    dimension `p` is the old dimension `layout.order[p]`. The body stays the
    same (`op.detach_region(op.body)`).
    """
    raise NotImplementedError


# ---------------------------------------------------------------------------
# The pass
# ---------------------------------------------------------------------------


@dataclass
class ChooseLayout(RewritePattern):
    """Chooses and applies a layout for every generic on tensors."""

    generic: int = -1  # the generic to force a choice on; -1: cost model for all
    order: tuple[int, ...] = ()
    operand: int = -1
    permutation: tuple[int, ...] = ()

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: GenericOp, rewriter: PatternRewriter) -> None:
        if not isinstance(op.output.type, TensorType):
            return
        if self.generic < 0:
            layout = choose_layout(op)
        else:
            assert op.parent_block() is not None
            generics = [g for g in op.parent_block().ops if isinstance(g, GenericOp)]
            if generics.index(op) != self.generic:
                return
            layout = self.forced(op)
            if layout is None or not is_legal(op, layout):
                return
        if not layout.changes_nothing():
            apply_layout(op, layout, rewriter)

    def forced(self, op: GenericOp) -> Layout | None:
        n = len(op.iterators())
        order = self.order or tuple(range(n))
        permutations: list[tuple[int, ...] | None] = [None] * len(op.inputs)
        if self.operand >= 0:
            if self.operand >= len(op.inputs) or not self.permutation:
                return None
            permutations[self.operand] = self.permutation
        return Layout(tuple(order), tuple(permutations))


@dataclass(frozen=True)
class LayoutPass(ModulePass):
    """Choose the loop order and the layout of the constants of every generic."""

    name = "algeco-layout"

    # Force a choice on generic number `generic` (from 0, in the order of the
    # function) instead of using the cost model; the other generics stay as
    # they are. Still checked for legality.
    generic: int = -1
    order: tuple[int, ...] = ()
    operand: int = -1
    permutation: tuple[int, ...] = ()

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        # One sweep: the new generics are not visited again.
        PatternRewriteWalker(
            ChooseLayout(self.generic, self.order, self.operand, self.permutation),
            apply_recursively=False,
        ).rewrite_module(op)

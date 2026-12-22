"""Task 3, part 1: `algeco-fuse-copies`.

Run with `pixi run test -m task3_part1`.
"""

import numpy as np
import pytest
from xdsl.pattern_rewriter import PatternRewriter

import algeco
from algeco.context import make_context
from algeco.dialects.algeco import GenericOp, TransposeOp
from algeco.interpret import interpret
from algeco.pipeline import parse_module, run_passes
from algeco.transforms.fuse_copies import can_fuse_copy, is_copy
from algeco.transforms.fuse_generic import FuseElementwise

pytestmark = pytest.mark.task3_part1

GENERALIZE = "algeco-generalize"
FUSE_COPIES = "algeco-generalize,algeco-fuse-copies,dce"


def parse(text):
    return parse_module(make_context(), text)


def transformed(text, passes):
    module = parse(text)
    run_passes(make_context(), module, passes)
    module.verify()
    return module


def rand(*shape, seed=0):
    return np.random.default_rng(seed).standard_normal(shape, dtype=np.float32)


def generics(module):
    return [op for op in module.walk() if isinstance(op, GenericOp)]


# x @ transpose(w): after generalization, a transpose, a fill and a product.
LINEAR = """
func.func @f(%x: tensor<4x3xf32>, %w: tensor<5x3xf32>) -> tensor<4x5xf32> {
  %t = algeco.transpose %w {permutation = array<i64: 1, 0>}
         : tensor<5x3xf32> -> tensor<3x5xf32>
  %r = algeco.matmul %x, %t : (tensor<4x3xf32>, tensor<3x5xf32>) -> tensor<4x5xf32>
  func.return %r : tensor<4x5xf32>
}
"""

# The same transpose read by two operations.
TWO_USES = """
func.func @f(%x: tensor<4x3xf32>, %w: tensor<5x3xf32>, %y: tensor<3x5xf32>)
    -> tensor<3x5xf32> {
  %t = algeco.transpose %w {permutation = array<i64: 1, 0>}
         : tensor<5x3xf32> -> tensor<3x5xf32>
  %a = algeco.add %t, %y : tensor<3x5xf32>
  %b = algeco.max %t, %a : tensor<3x5xf32>
  func.return %b : tensor<3x5xf32>
}
"""

# A broadcast of a transpose: two copies in a row.
COPY_OF_COPY = """
func.func @f(%x: tensor<4x3x2xf32>, %w: tensor<2x3xf32>) -> tensor<4x3x2xf32> {
  %t = algeco.transpose %w {permutation = array<i64: 1, 0>}
         : tensor<2x3xf32> -> tensor<3x2xf32>
  %b = algeco.broadcast %t : tensor<3x2xf32> -> tensor<4x3x2xf32>
  %r = algeco.add %x, %b : tensor<4x3x2xf32>
  func.return %r : tensor<4x3x2xf32>
}
"""


def by_kind(module):
    """The generics of LINEAR after generalization: transpose, fill, product."""
    transpose, fill, product = generics(module)
    return transpose, fill, product


def test_is_copy():
    module = transformed(LINEAR, GENERALIZE)
    transpose, fill, product = by_kind(module)
    assert is_copy(transpose)
    assert not is_copy(fill)  # no input: it yields a constant
    assert not is_copy(product)


def test_broadcast_is_a_copy_and_add_is_not():
    module = transformed(COPY_OF_COPY, GENERALIZE)
    transpose, broadcast, add = generics(module)
    assert is_copy(transpose) and is_copy(broadcast)
    assert not is_copy(add)


def test_a_body_that_computes_is_not_a_copy():
    text = """
    func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {
      %e = tensor.empty() : tensor<4xf32>
      %r = algeco.generic ins(%x : tensor<4xf32>) outs(%e : tensor<4xf32>)
          attributes {indexing_maps = [affine_map<(i) -> (i)>, affine_map<(i) -> (i)>],
                      iterator_types = ["parallel"]} {
      ^bb0(%a: f32, %o: f32):
        %s = arith.addf %a, %a : f32
        algeco.yield %s : f32
      } -> tensor<4xf32>
      func.return %r : tensor<4xf32>
    }
    """
    (op,) = generics(parse(text))
    assert not is_copy(op)


def test_a_copy_may_fuse_into_a_reduction():
    module = transformed(LINEAR, GENERALIZE)
    transpose, fill, product = by_kind(module)
    assert can_fuse_copy(transpose, product)
    assert not can_fuse_copy(fill, product)  # read as outs, and not a copy


def test_fuse_transpose_into_matmul():
    module = transformed(LINEAR, FUSE_COPIES)
    fill, product = generics(module)
    assert str(product.maps()[1]) == "(d0, d1, d2) -> (d1, d2)"  # w[j, k]
    assert product.inputs[1].name_hint == "w"
    x, w = rand(4, 3), rand(5, 3, seed=1)
    # Same products, added in the same order: bit-identical.
    expected = interpret(transformed(LINEAR, GENERALIZE), x, w)
    assert np.array_equal(interpret(module, x, w), expected)


def test_a_copy_with_two_uses_fuses_into_both():
    module = transformed(TWO_USES, FUSE_COPIES)
    assert len(generics(module)) == 2  # the add and the max
    for op in generics(module):
        assert not any(
            isinstance(v.owner, GenericOp) and is_copy(v.owner) for v in op.inputs
        )
    x, w, y = rand(4, 3), rand(5, 3, seed=1), rand(3, 5, seed=2)
    expected = np.maximum(w.T, w.T + y)
    np.testing.assert_array_equal(interpret(module, x, w, y), expected)


def test_copies_of_copies():
    module = transformed(COPY_OF_COPY, FUSE_COPIES)
    (add,) = generics(module)
    assert str(add.maps()[1]) == "(d0, d1, d2) -> (d2, d1)"
    x, w = rand(4, 3, 2), rand(2, 3, seed=1)
    np.testing.assert_array_equal(interpret(module, x, w), x + w.T)


def test_pytorch_mlp_has_no_copies_left_but_the_bias():
    rng = np.random.default_rng(0)
    w1, b1, w2, b2 = (
        rng.standard_normal(s, dtype=np.float32)
        for s in [(16, 8), (16,), (4, 16), (4,)]
    )

    def model(x):
        return algeco.linear(algeco.relu(algeco.linear(x, w1, b1)), w2, b2)

    passes = "canonicalize,algeco-generalize,algeco-fuse,dce,algeco-fuse-copies,dce"
    f = algeco.jit(model, frontend="algeco", passes=passes)
    x = rng.standard_normal((3, 8), dtype=np.float32)
    module = f.compile(x).module
    assert not [op for op in module.walk() if isinstance(op, TransposeOp)]
    copies = [op for op in generics(module) if is_copy(op)]
    # The bias broadcasts: read as `outs` of the products (bias folding).
    assert len(copies) == 2
    assert all(
        op.result.uses and all(u.index == 2 for u in op.result.uses) for op in copies
    )
    expected = np.maximum(x @ w1.T + b1, 0) @ w2.T + b2
    np.testing.assert_allclose(f(x), expected, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# Your `FuseElementwise.fuse` of Task 2, with a reduction as consumer
# ---------------------------------------------------------------------------
# In Task 2, `fuse` only ever got all-parallel consumers. `FuseCopy` also hands
# it products: the fused op must keep the consumer's iteration space, iterator
# types and output (the body reads it as the accumulator). These tests call
# `fuse` directly, on generics, so they need nothing else of Task 3.

# A transpose (as a generic) read as the right operand of a product.
COPY_INTO_PRODUCT = """
func.func @f(%x: tensor<4x3xf32>, %w: tensor<5x3xf32>, %init: tensor<4x5xf32>)
    -> tensor<4x5xf32> {
  %e = tensor.empty() : tensor<3x5xf32>
  %t = algeco.generic ins(%w : tensor<5x3xf32>) outs(%e : tensor<3x5xf32>)
       attributes {indexing_maps = [affine_map<(d0, d1) -> (d1, d0)>,
                                    affine_map<(d0, d1) -> (d0, d1)>],
                   iterator_types = ["parallel", "parallel"]} {
  ^bb0(%a: f32, %o: f32):
    algeco.yield %a : f32
  } -> tensor<3x5xf32>
  %r = algeco.generic ins(%x, %t : tensor<4x3xf32>, tensor<3x5xf32>)
       outs(%init : tensor<4x5xf32>)
       attributes {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>,
                                    affine_map<(d0, d1, d2) -> (d2, d1)>,
                                    affine_map<(d0, d1, d2) -> (d0, d1)>],
                   iterator_types = ["parallel", "parallel", "reduction"]} {
  ^bb0(%a: f32, %b: f32, %acc: f32):
    %p = arith.mulf %a, %b : f32
    %s = arith.addf %acc, %p : f32
    algeco.yield %s : f32
  } -> tensor<4x5xf32>
  func.return %r : tensor<4x5xf32>
}
"""

# A broadcast (as a generic) of a vector, read as the left operand of a product.
BROADCAST_INTO_PRODUCT = """
func.func @f(%v: tensor<3xf32>, %w: tensor<3x5xf32>, %init: tensor<4x5xf32>)
    -> tensor<4x5xf32> {
  %e = tensor.empty() : tensor<4x3xf32>
  %b = algeco.generic ins(%v : tensor<3xf32>) outs(%e : tensor<4x3xf32>)
       attributes {indexing_maps = [affine_map<(d0, d1) -> (d1)>,
                                    affine_map<(d0, d1) -> (d0, d1)>],
                   iterator_types = ["parallel", "parallel"]} {
  ^bb0(%a: f32, %o: f32):
    algeco.yield %a : f32
  } -> tensor<4x3xf32>
  %r = algeco.generic ins(%b, %w : tensor<4x3xf32>, tensor<3x5xf32>)
       outs(%init : tensor<4x5xf32>)
       attributes {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>,
                                    affine_map<(d0, d1, d2) -> (d2, d1)>,
                                    affine_map<(d0, d1, d2) -> (d0, d1)>],
                   iterator_types = ["parallel", "parallel", "reduction"]} {
  ^bb0(%a: f32, %c: f32, %acc: f32):
    %p = arith.mulf %a, %c : f32
    %s = arith.addf %acc, %p : f32
    algeco.yield %s : f32
  } -> tensor<4x5xf32>
  func.return %r : tensor<4x5xf32>
}
"""


def fused_by_your_fuse(text, index):
    module = parse(text)
    copy, product = generics(module)
    FuseElementwise().fuse(copy, product, index, PatternRewriter(product))
    module.verify()
    return module


@pytest.mark.parametrize(
    "text, index, maps",
    [
        (
            COPY_INTO_PRODUCT,
            1,
            ["(d0, d2)", "(d1, d2)", "(d0, d1)"],  # x[i, k], w[j, k], out[i, j]
        ),
        (
            BROADCAST_INTO_PRODUCT,
            0,
            ["(d2)", "(d2, d1)", "(d0, d1)"],  # v[k], w[k, j], out[i, j]
        ),
    ],
    ids=["transpose", "broadcast"],
)
def test_your_fuse_of_task2_into_a_reduction(text, index, maps):
    module = fused_by_your_fuse(text, index)
    (fused,) = generics(module)
    assert fused.iterators() == ["parallel", "parallel", "reduction"]
    assert [str(m).split(" -> ")[1] for m in fused.maps()] == maps
    assert fused.output.name_hint == "init"  # the accumulator stays the output


@pytest.mark.parametrize(
    "text, index, shapes",
    [
        (COPY_INTO_PRODUCT, 1, [(4, 3), (5, 3), (4, 5)]),
        (BROADCAST_INTO_PRODUCT, 0, [(3,), (3, 5), (4, 5)]),
    ],
    ids=["transpose", "broadcast"],
)
def test_your_fuse_of_task2_into_a_reduction_is_bit_identical(text, index, shapes):
    args = [rand(*s, seed=n) for n, s in enumerate(shapes)]
    expected = interpret(parse(text), *args)
    assert np.array_equal(interpret(fused_by_your_fuse(text, index), *args), expected)

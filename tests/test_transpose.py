"""Task 3, part 1: the transpose (`transforms/transposes.py`).

Run with `pixi run test -m task3_part1`. The tests of the frontend and of the
op itself are provided code and are not marked.
"""

import numpy as np
import pytest
from xdsl.dialects import arith
from xdsl.ir.affine import AffineExpr, AffineMap
from xdsl.utils.exceptions import VerifyException

import algeco
from algeco.context import make_context
from algeco.dialects.algeco import GenericOp, TransposeOp
from algeco.frontend import Const, MatMul, Transpose, Var
from algeco.interpret import interpret
from algeco.pipeline import parse_module, run_passes
from algeco.transforms.transposes import compose, transpose_map

part1 = pytest.mark.task3_part1


def parse(text):
    return parse_module(make_context(), text)


def transformed(text, passes):
    module = parse(text)
    run_passes(make_context(), module, passes)
    module.verify()
    return module


def rand(*shape, seed=0):
    return np.random.default_rng(seed).standard_normal(shape, dtype=np.float32)


def ops(module, type_):
    return [op for op in module.walk() if isinstance(op, type_)]


def d(n):
    return AffineExpr.dimension(n)


def transpose_function(permutation, shape, name="f"):
    """A function that returns the transpose of its argument."""
    result = [shape[p] for p in permutation]
    t = "x".join(map(str, shape))
    r = "x".join(map(str, result))
    perm = ", ".join(map(str, permutation))
    return f"""
    func.func @{name}(%x: tensor<{t}xf32>) -> tensor<{r}xf32> {{
      %t = algeco.transpose %x {{permutation = array<i64: {perm}>}}
             : tensor<{t}xf32> -> tensor<{r}xf32>
      func.return %t : tensor<{r}xf32>
    }}
    """


TWICE = """
func.func @f(%x: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %a = algeco.transpose %x {permutation = array<i64: 1, 2, 0>}
         : tensor<2x3x4xf32> -> tensor<3x4x2xf32>
  %b = algeco.transpose %a {permutation = array<i64: 2, 0, 1>}
         : tensor<3x4x2xf32> -> tensor<2x3x4xf32>
  func.return %b : tensor<2x3x4xf32>
}
"""

CONSTANT = """
func.func @f() -> tensor<3x2xf32> {
  %w = arith.constant dense<[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]> : tensor<2x3xf32>
  %t = algeco.transpose %w {permutation = array<i64: 1, 0>}
         : tensor<2x3xf32> -> tensor<3x2xf32>
  func.return %t : tensor<3x2xf32>
}
"""


# ---------------------------------------------------------------------------
# The frontend and the op (provided)
# ---------------------------------------------------------------------------


def test_transpose_node():
    x = Var("x", (2, 3))
    assert isinstance(x.T, Transpose) and x.T.shape == (3, 2)
    assert np.transpose(x).permutation == (1, 0)
    t = algeco.transpose(Var("y", (2, 3, 4)), (2, 0, 1))
    assert t.shape == (4, 2, 3)
    with pytest.raises(ValueError, match="not a permutation"):
        algeco.transpose(x, (0, 0))


def test_transpose_of_an_array_is_a_constant():
    t = algeco.transpose(np.ones((2, 3), dtype=np.float32))
    assert isinstance(t.operand, Const) and t.shape == (3, 2)


def test_linear_is_x_times_w_transposed_plus_b():
    w, b = rand(5, 3), rand(5, seed=1)
    tree = algeco.linear(Var("x", (4, 3)), w, b)
    (matmul, bias) = tree.operands
    assert isinstance(matmul, MatMul) and isinstance(matmul.rhs, Transpose)
    assert bias.shape == (4, 5)


@pytest.mark.parametrize("frontend", ["loops", "algeco"])
def test_transpose_matches_numpy(frontend):
    x, w, b = rand(4, 3), rand(5, 3, seed=1), rand(5, seed=2)

    @algeco.jit(frontend=frontend)
    def f(x):
        return algeco.linear(x, w, b) + algeco.transpose(algeco.transpose(x @ w.T))

    expected = (x @ w.T + b) + (x @ w.T)
    np.testing.assert_allclose(f(x), expected, rtol=1e-5, atol=1e-5)


def test_algeco_emitter_emits_transpose():
    w = rand(5, 3)

    @algeco.jit(frontend="algeco")
    def f(x):
        return x @ algeco.transpose(w)

    module = f.emit(rand(4, 3))
    (op,) = ops(module, TransposeOp)
    assert op.perm() == (1, 0)


def test_transpose_op_roundtrip():
    text = transpose_function((1, 0), (2, 3))
    module = parse(text)
    module.verify()
    (op,) = ops(module, TransposeOp)
    assert op.perm() == (1, 0)
    assert op.result.type.get_shape() == (3, 2)
    assert "permutation = array<i64: 1, 0>" in str(module)


@pytest.mark.parametrize(
    "permutation, result, message",
    [
        ("0, 0", "2x3", "not a permutation"),
        ("1, 0", "2x3", "result must be 3x2"),
        ("1, 0, 2", "3x2", "not a permutation"),
    ],
)
def test_transpose_op_verifier(permutation, result, message):
    text = f"""
    func.func @f(%x: tensor<2x3xf32>) -> tensor<{result}xf32> {{
      %t = algeco.transpose %x {{permutation = array<i64: {permutation}>}}
             : tensor<2x3xf32> -> tensor<{result}xf32>
      func.return %t : tensor<{result}xf32>
    }}
    """
    with pytest.raises(VerifyException, match=message):
        parse(text).verify()


def test_identity_transpose_folds_away():
    module = transformed(transpose_function((0, 1), (2, 3)), "canonicalize")
    assert not ops(module, TransposeOp)


def test_canonicalize_does_not_fold_constant_transposes():
    module = transformed(CONSTANT, "canonicalize")
    assert len(ops(module, TransposeOp)) == 1


# ---------------------------------------------------------------------------
# Permutations
# ---------------------------------------------------------------------------


@part1
@pytest.mark.parametrize(
    "p, q",
    [
        ((1, 0), (1, 0)),
        ((1, 2, 0), (2, 0, 1)),
        ((1, 2, 0), (1, 2, 0)),
        ((0, 1), (1, 0)),
    ],
)
def test_compose_matches_numpy(p, q):
    shape = (2, 3, 4)[: len(p)]
    x = np.arange(np.prod(shape)).reshape(shape)
    assert np.array_equal(x.transpose(p).transpose(q), x.transpose(compose(p, q)))


@part1
@pytest.mark.parametrize(
    "permutation, results",
    [
        ((1, 0), (1, 0)),
        ((0, 1), (0, 1)),
        ((1, 2, 0), (2, 0, 1)),
        ((2, 0, 1), (1, 2, 0)),
    ],
)
def test_transpose_map(permutation, results):
    rank = len(permutation)
    assert transpose_map(permutation) == AffineMap(
        rank, 0, tuple(d(r) for r in results)
    )


# ---------------------------------------------------------------------------
# Rewrites
# ---------------------------------------------------------------------------


@part1
def test_compose_transposes():
    module = transformed(TWICE, "canonicalize")
    # (1, 2, 0) then (2, 0, 1) is the identity, which the folder removes.
    assert not ops(module, TransposeOp)
    x = rand(2, 3, 4)
    assert np.array_equal(interpret(module, x), x)


@part1
def test_compose_transposes_keeps_the_inner_one_for_its_other_uses():
    text = """
    func.func @f(%x: tensor<2x3xf32>) -> tensor<3x2xf32> {
      %a = algeco.transpose %x {permutation = array<i64: 1, 0>}
             : tensor<2x3xf32> -> tensor<3x2xf32>
      %b = algeco.transpose %a {permutation = array<i64: 1, 0>}
             : tensor<3x2xf32> -> tensor<2x3xf32>
      %c = algeco.transpose %b {permutation = array<i64: 1, 0>}
             : tensor<2x3xf32> -> tensor<3x2xf32>
      %r = algeco.add %a, %c : tensor<3x2xf32>
      func.return %r : tensor<3x2xf32>
    }
    """
    module = transformed(text, "canonicalize")
    x = rand(2, 3)
    np.testing.assert_array_equal(interpret(module, x), x.T + x.T)
    assert all(op.input.owner is not op for op in ops(module, TransposeOp))
    assert not any(
        isinstance(op.input.owner, TransposeOp) for op in ops(module, TransposeOp)
    )


@part1
@pytest.mark.parametrize(
    "permutation, shape",
    [((1, 0), (2, 3)), ((1, 2, 0), (2, 3, 4)), ((2, 0, 1), (2, 3, 4))],
)
def test_generalize_transpose(permutation, shape):
    module = transformed(transpose_function(permutation, shape), "algeco-generalize")
    assert not ops(module, TransposeOp)
    (generic,) = ops(module, GenericOp)
    rank = len(shape)
    assert generic.iterators() == ["parallel"] * rank
    assert generic.maps() == [transpose_map(permutation), AffineMap.identity(rank)]
    x = rand(*shape)
    assert np.array_equal(interpret(module, x), x.transpose(permutation))


@part1
def test_fold_constants_computes_the_transpose():
    module = transformed(CONSTANT, "algeco-fold-constants,dce")
    assert not ops(module, TransposeOp)
    (constant,) = ops(module, arith.ConstantOp)
    assert constant.result.type.get_shape() == (3, 2)
    expected = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32).T
    assert np.array_equal(interpret(module), expected)


@part1
def test_fold_constants_leaves_other_transposes():
    module = transformed(transpose_function((1, 0), (2, 3)), "algeco-fold-constants")
    assert len(ops(module, TransposeOp)) == 1


@part1
def test_fold_transpose_of_integers():
    text = """
    func.func @f() -> tensor<3x2xi32> {
      %w = arith.constant dense<[[1, 2, 3], [4, 5, 6]]> : tensor<2x3xi32>
      %t = algeco.transpose %w {permutation = array<i64: 1, 0>}
             : tensor<2x3xi32> -> tensor<3x2xi32>
      func.return %t : tensor<3x2xi32>
    }
    """
    module = transformed(text, "algeco-fold-constants")
    assert not ops(module, TransposeOp)
    assert np.array_equal(interpret(module), np.array([[1, 4], [2, 5], [3, 6]]))

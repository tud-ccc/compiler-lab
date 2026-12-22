"""Task 3, part 2: `algeco-layout`.

Run with `pixi run test -m task3_part2`.
"""

import numpy as np
import pytest
from xdsl.ir.affine import AffineExpr, AffineMap
from xdsl.pattern_rewriter import PatternRewriter

import algeco
from algeco.context import make_context
from algeco.dialects.algeco import GenericOp, TransposeOp
from algeco.interpret import interpret
from algeco.pipeline import parse_module, run_passes
from algeco.transforms.layout import (
    Layout,
    apply_layout,
    candidates,
    choose_layout,
    layout_cost,
    permuted_map,
    transposed_map,
)

pytestmark = pytest.mark.task3_part2
P, R = "parallel", "reduction"


def parse(text):
    return parse_module(make_context(), text)


def transformed(text, passes):
    module = parse(text)
    run_passes(make_context(), module, passes)
    module.verify()
    return module


def rand(*shape, seed=0):
    return np.random.default_rng(seed).standard_normal(shape, dtype=np.float32)


def bits(a):
    return np.asarray(a, dtype=np.float32).view(np.uint32)


def generics(module):
    return [op for op in module.walk() if isinstance(op, GenericOp)]


def amap(*results, dims=3):
    """`amap(2, 1)` is (d0, d1, d2) -> (d2, d1)."""
    return AffineMap(dims, 0, tuple(AffineExpr.dimension(r) for r in results))


def matmul_function(w_shape, w_map, sizes=(4, 6, 8)):
    """A matmul generic on a constant w, read with `w_map`; (i, j, k) = sizes."""
    m, n, k = sizes
    rows, cols = w_shape
    values = np.arange(rows * cols, dtype=np.float32).reshape(w_shape) / 7
    dense = "[" + ", ".join("[" + ", ".join(map(str, r)) + "]" for r in values) + "]"
    return f"""
    func.func @f(%x: tensor<{m}x{k}xf32>, %init: tensor<{m}x{n}xf32>)
        -> tensor<{m}x{n}xf32> {{
      %w = arith.constant dense<{dense}> : tensor<{rows}x{cols}xf32>
      %r = algeco.generic ins(%x, %w : tensor<{m}x{k}xf32>, tensor<{rows}x{cols}xf32>)
             outs(%init : tensor<{m}x{n}xf32>)
          attributes {{indexing_maps = [affine_map<(i, j, k) -> (i, k)>,
                                       affine_map<(i, j, k) -> {w_map}>,
                                       affine_map<(i, j, k) -> (i, j)>],
                      iterator_types = ["parallel", "parallel", "reduction"]}} {{
      ^bb0(%a: f32, %b: f32, %acc: f32):
        %p = arith.mulf %a, %b : f32
        %s = arith.addf %acc, %p : f32
        algeco.yield %s : f32
      }} -> tensor<{m}x{n}xf32>
      func.return %r : tensor<{m}x{n}xf32>
    }}
    """


# w stored (k, n), as in Tasks 1-2, and (n, k), as PyTorch stores it.
KN = matmul_function((8, 6), "(k, j)")
NK = matmul_function((6, 8), "(j, k)")
# Layer 2 of the MLP: a narrow output, n = 10.
NK_NARROW = matmul_function((10, 256), "(j, k)", sizes=(64, 10, 256))

AXPY = (0, 2, 1)


# ---------------------------------------------------------------------------
# Maps
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "results, order, expected",
    [
        ((2, 1), (0, 2, 1), (1, 2)),
        ((0, 2), (0, 2, 1), (0, 1)),
        ((0, 1), (0, 2, 1), (0, 2)),
        ((0, 1), (0, 1, 2), (0, 1)),
        ((2, 0), (2, 0, 1), (0, 1)),
    ],
)
def test_permuted_map(results, order, expected):
    assert permuted_map(amap(*results), order) == amap(*expected)


def test_permuted_map_keeps_constants():
    m = AffineMap(2, 0, (AffineExpr.dimension(1), AffineExpr.constant(0)))
    expected = AffineMap(2, 0, (AffineExpr.dimension(0), AffineExpr.constant(0)))
    assert permuted_map(m, (1, 0)) == expected


@pytest.mark.parametrize(
    "results, permutation, expected",
    [
        ((1, 2), (1, 0), (2, 1)),
        ((2, 1), (1, 0), (1, 2)),
        ((0, 1, 2), (2, 0, 1), (2, 0, 1)),
    ],
)
def test_transposed_map(results, permutation, expected):
    dims = max(3, len(results))
    assert transposed_map(amap(*results, dims=dims), permutation) == amap(
        *expected, dims=dims
    )


# ---------------------------------------------------------------------------
# The cost model
# ---------------------------------------------------------------------------


MATMUL_KN = [amap(0, 2), amap(2, 1), amap(0, 1)]
MATMUL_NK = [amap(0, 2), amap(1, 2), amap(0, 1)]


def test_cost_of_strided_accesses_comes_first():
    sizes = (4, 6, 8)
    # w[k, j] with k innermost jumps a row per iteration.
    strided, reduction, _ = layout_cost(MATMUL_KN, [P, P, R], sizes, 2)
    assert (strided, reduction) == (1, True)
    # x[i, k] and out[i, j] jump with i innermost.
    assert layout_cost(MATMUL_KN, [P, P, R], sizes, 0)[:2] == (2, False)
    assert layout_cost(MATMUL_KN, [P, P, R], sizes, 1)[:2] == (0, False)


def test_cost_dot_against_axpy():
    sizes = (64, 256, 64)
    dot = layout_cost(MATMUL_NK, [P, P, R], sizes, 2)  # w[j, k], k innermost
    axpy = layout_cost(MATMUL_KN, [P, P, R], sizes, 1)  # w[k, j], j innermost
    assert dot[:2] == (0, True) and axpy[:2] == (0, False)
    assert axpy < dot


def test_cost_uses_the_cache_lines_of_task1():
    # An elementwise op: both orders read contiguously, the cache lines differ.
    maps = [amap(0, 1, dims=2), amap(0, 1, dims=2)]
    assert layout_cost(maps, [P, P], (8, 64), 1) == (
        0,
        False,
        pytest.approx(2 * 4 / 64),
    )


def test_repeated_dimension_is_strided():
    # A diagonal read, a[j, j], jumps through memory along j.
    maps = [amap(1, 1, dims=2), amap(0, 1, dims=2)]
    assert layout_cost(maps, [P, P], (8, 8), 1)[0] == 1


# ---------------------------------------------------------------------------
# The choice
# ---------------------------------------------------------------------------


def test_candidates():
    (op,) = generics(parse(KN))
    layouts = list(candidates(op))
    # The order with the reduction outermost is legal, too: the sums keep their order.
    assert len(layouts) == 6 * 2
    assert layouts[0] == Layout((0, 1, 2), (None, None))
    assert Layout(AXPY, (None, (1, 0))) in layouts


def test_weights_stored_k_n_stay_and_the_loops_turn_to_axpy():
    (op,) = generics(parse(KN))
    assert choose_layout(op) == Layout(AXPY, (None, None))


def test_weights_stored_n_k_are_transposed_for_axpy():
    (op,) = generics(parse(NK))
    assert choose_layout(op) == Layout(AXPY, (None, (1, 0)))


def test_narrow_layer_two_is_transposed_too():
    (op,) = generics(parse(NK_NARROW))
    assert choose_layout(op) == Layout(AXPY, (None, (1, 0)))


def test_elementwise_ops_stay_as_they_are():
    text = """
    func.func @f(%x: tensor<4x8xf32>, %b: tensor<8xf32>) -> tensor<4x8xf32> {
      %e = tensor.empty() : tensor<4x8xf32>
      %r = algeco.generic ins(%x, %b : tensor<4x8xf32>, tensor<8xf32>)
                          outs(%e : tensor<4x8xf32>)
          attributes {indexing_maps = [affine_map<(i, j) -> (i, j)>,
                                       affine_map<(i, j) -> (j)>,
                                       affine_map<(i, j) -> (i, j)>],
                      iterator_types = ["parallel", "parallel"]} {
      ^bb0(%a: f32, %c: f32, %o: f32):
        %s = arith.addf %a, %c : f32
        algeco.yield %s : f32
      } -> tensor<4x8xf32>
      func.return %r : tensor<4x8xf32>
    }
    """
    (op,) = generics(parse(text))
    assert choose_layout(op).changes_nothing()


# ---------------------------------------------------------------------------
# The rewrite
# ---------------------------------------------------------------------------


def rewrite(text, layout):
    module = parse(text)
    (op,) = generics(module)
    rewriter = PatternRewriter(op)
    apply_layout(op, layout, rewriter)
    module.verify()
    return module


@pytest.mark.parametrize("text", [KN, NK], ids=["w_kn", "w_nk"])
@pytest.mark.parametrize("order", [(0, 1, 2), (0, 2, 1), (1, 0, 2), (2, 0, 1)])
@pytest.mark.parametrize("permutation", [None, (1, 0)])
def test_apply_layout_is_bit_identical(text, order, permutation):
    module = rewrite(text, Layout(order, (None, permutation)))
    x, init = rand(4, 8), rand(4, 6, seed=1)
    assert np.array_equal(
        bits(interpret(module, x, init)), bits(interpret(parse(text), x, init))
    )


def test_apply_layout_inserts_a_transpose_and_permutes_the_maps():
    module = rewrite(NK, Layout(AXPY, (None, (1, 0))))
    (transpose,) = [op for op in module.walk() if isinstance(op, TransposeOp)]
    (op,) = generics(module)
    assert transpose.perm() == (1, 0)
    assert op.inputs[1] is transpose.result
    assert op.iterators() == [P, R, P]
    # (i, k, j): x[i, k], wt[k, j], out[i, j]
    assert op.maps() == [amap(0, 1), amap(1, 2), amap(0, 2)]


# ---------------------------------------------------------------------------
# The pass
# ---------------------------------------------------------------------------

FOLD = ",algeco-fold-constants"


def test_pass_with_fold_leaves_a_transposed_constant():
    module = transformed(NK, "algeco-layout" + FOLD)
    assert not [op for op in module.walk() if isinstance(op, TransposeOp)]
    (op,) = generics(module)
    assert op.inputs[1].type.get_shape() == (8, 6)
    x, init = rand(4, 8), rand(4, 6, seed=1)
    assert np.array_equal(
        bits(interpret(module, x, init)), bits(interpret(parse(NK), x, init))
    )


def test_forced_order():
    module = transformed(KN, "algeco-layout{generic=0 order=0,2,1}")
    (op,) = generics(module)
    assert op.iterators() == [P, R, P]
    assert not [o for o in module.walk() if isinstance(o, TransposeOp)]


def test_forced_relayout():
    module = transformed(KN, "algeco-layout{generic=0 operand=1 permutation=1,0}")
    (op,) = generics(module)
    assert op.iterators() == [P, P, R]
    assert isinstance(op.inputs[1].owner, TransposeOp)


def test_forced_relayout_of_an_argument_is_allowed():
    module = transformed(KN, "algeco-layout{generic=0 operand=0 permutation=1,0}")
    (op,) = generics(module)
    assert isinstance(op.inputs[0].owner, TransposeOp)


@pytest.mark.parametrize(
    "options",
    [
        "generic=0 order=0,1",  # not a permutation of the 3 dimensions
        "generic=0 order=0,0,1",
        "generic=0 operand=1 permutation=0,1,2",  # w has 2 dimensions
        "generic=0 operand=5 permutation=1,0",  # no input 5
        "generic=1 order=0,2,1",  # there is no generic 1
    ],
)
def test_illegal_forced_choices_change_nothing(options):
    before = str(parse(KN))
    assert str(transformed(KN, f"algeco-layout{{{options}}}")) == before


def test_forced_order_must_keep_the_reductions_in_order():
    text = """
    func.func @f(%x: tensor<4x5xf32>, %init: tensor<f32>) -> tensor<f32> {
      %r = algeco.generic ins(%x : tensor<4x5xf32>) outs(%init : tensor<f32>)
          attributes {indexing_maps = [affine_map<(i, j) -> (i, j)>,
                                       affine_map<(i, j) -> ()>],
                      iterator_types = ["reduction", "reduction"]} {
      ^bb0(%a: f32, %acc: f32):
        %s = arith.addf %acc, %a : f32
        algeco.yield %s : f32
      } -> tensor<f32>
      func.return %r : tensor<f32>
    }
    """
    before = str(parse(text))
    assert str(transformed(text, "algeco-layout{generic=0 order=1,0}")) == before


# ---------------------------------------------------------------------------
# The MLP, both ways
# ---------------------------------------------------------------------------

PHASES = (
    "canonicalize,algeco-generalize,algeco-fuse,dce,algeco-fuse-copies,dce,"
    "algeco-layout,algeco-fold-constants,algeco-generalize,dce"
)


def mlps():
    rng = np.random.default_rng(0)
    w1, b1, w2, b2 = (
        rng.standard_normal(s, dtype=np.float32)
        for s in [(8, 16), (16,), (16, 4), (4,)]
    )
    w1_pt, w2_pt = w1.T.copy(), w2.T.copy()

    def mlp(x):
        return algeco.relu(x @ w1 + b1) @ w2 + b2

    def pytorch(x):
        return algeco.linear(algeco.relu(algeco.linear(x, w1_pt, b1)), w2_pt, b2)

    def reference(x):
        return np.maximum(x @ w1 + b1, 0) @ w2 + b2

    return mlp, pytorch, reference


@pytest.mark.parametrize("model", ["mlp", "pytorch"])
def test_both_mlps_end_up_in_axpy_form_with_weights_k_n(model):
    mlp, pytorch, reference = mlps()
    f = algeco.jit(mlp if model == "mlp" else pytorch, frontend="algeco", passes=PHASES)
    x = rand(3, 8)
    module = f.compile(x).module
    assert not [op for op in module.walk() if isinstance(op, TransposeOp)]
    products = [op for op in generics(module) if "reduction" in op.iterators()]
    assert len(products) == 2
    for op in products:
        assert op.iterators() == [P, R, P]
        assert op.inputs[1].type.get_shape() in ((8, 16), (16, 4))
    np.testing.assert_allclose(f(x), reference(x), rtol=1e-5, atol=1e-5)

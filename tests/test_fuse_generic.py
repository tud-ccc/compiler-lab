"""Task 2, part 4: `algeco-fuse`.

Run with `pixi run test -m task2_part4`.
"""

import numpy as np
import pytest
from xdsl.dialects import memref
from xdsl.ir.affine import AffineExpr, AffineMap

import algeco
from algeco.context import make_context
from algeco.dialects.algeco import GenericOp
from algeco.frontend import relu
from algeco.interpret import interpret
from algeco.pipeline import parse_module, run_passes
from algeco.transforms.fuse_generic import (
    can_fuse,
    fused_map,
    is_elementwise_add,
    is_sum,
    is_zero_fill,
)

pytestmark = pytest.mark.task2_part4

GENERALIZE = "algeco-generalize"
FUSE = "algeco-generalize,algeco-fuse,dce"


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


def function(body, returned="%r", type="tensor<4x8xf32>"):
    """A function on %x, %y : 4x8, %w : 8x8, %b : 8 and %z : a scalar."""
    return f"""
    func.func @f(%x: tensor<4x8xf32>, %y: tensor<4x8xf32>, %w: tensor<8x8xf32>,
                 %b: tensor<8xf32>, %z: tensor<f32>) -> {type} {{
      {body}
      func.return {returned} : {type}
    }}"""


M = "tensor<4x8xf32>"
MATMUL = f"%m = algeco.matmul %x, %w : ({M}, tensor<8x8xf32>) -> {M}"
BIAS = f"%bc = algeco.broadcast %b : tensor<8xf32> -> {M}"
ZERO = f"%zc = algeco.broadcast %z : tensor<f32> -> {M}"

# Programs on named ops, generalized before fusing.
PROGRAMS = {
    "broadcast into add": function(f"{BIAS}\n %r = algeco.add %x, %bc : {M}"),
    "broadcast of a scalar into max": function(
        f"{ZERO}\n %r = algeco.max %x, %zc : {M}"
    ),
    "add into max": function(
        f"%s = algeco.add %x, %y : {M}\n %r = algeco.max %s, %y : {M}"
    ),
    "both inputs": function(f"{BIAS}\n {ZERO}\n %r = algeco.add %bc, %zc : {M}"),
    "a chain": function(
        f"{BIAS}\n %s = algeco.add %x, %bc : {M}\n {ZERO}\n"
        f"%r = algeco.max %s, %zc : {M}"
    ),
    "matmul, bias": function(f"{MATMUL}\n {BIAS}\n %r = algeco.add %m, %bc : {M}"),
    "bias, matmul": function(f"{MATMUL}\n {BIAS}\n %r = algeco.add %bc, %m : {M}"),
    "matmul, full tensor": function(f"{MATMUL}\n %r = algeco.add %m, %y : {M}"),
    "layer": function(
        f"{MATMUL}\n {BIAS}\n %s = algeco.add %m, %bc : {M}\n {ZERO}\n"
        f"%r = algeco.max %s, %zc : {M}"
    ),
    "result used twice": function(
        f"%s = algeco.add %x, %y : {M}\n %t = algeco.max %s, %y : {M}\n"
        f"%r = algeco.add %s, %t : {M}"
    ),
    "matmul used twice": function(
        f"{MATMUL}\n {BIAS}\n %s = algeco.add %m, %bc : {M}\n"
        f"%r = algeco.max %s, %m : {M}"
    ),
    "matmul into max": function(f"{MATMUL}\n %r = algeco.max %m, %y : {M}"),
}


def arguments():
    return [rand(4, 8, seed=1), rand(4, 8, seed=2), rand(8, 8, seed=3), rand(8), 0.0]


# ---------------------------------------------------------------------------
# Elementwise fusion
# ---------------------------------------------------------------------------


d, c = AffineExpr.dimension, AffineExpr.constant
IDENTITY = AffineMap.identity(2)


@pytest.mark.parametrize(
    "m, out, consumer, expected",
    [
        # a row, read elementwise
        ((d(1),), (d(0), d(1)), (d(0), d(1)), (d(1),)),
        # a row, read transposed
        ((d(1),), (d(0), d(1)), (d(1), d(0)), (d(0),)),
        # a producer that writes transposed
        ((d(0), d(1)), (d(1), d(0)), (d(0), d(1)), (d(1), d(0))),
        # a scalar
        ((), (d(0), d(1)), (d(0), d(1)), ()),
        # the consumer reads column 0 only
        ((d(0), d(1)), (d(0), d(1)), (d(0), c(0)), (d(0), c(0))),
        # a constant in the producer
        ((d(0), c(0)), (d(0), d(1)), (d(1), d(0)), (d(1), c(0))),
    ],
)
def test_fused_map(m, out, consumer, expected):
    result = fused_map(
        AffineMap(2, 0, m), AffineMap(2, 0, out), AffineMap(2, 0, consumer)
    )
    assert result == AffineMap(2, 0, expected)


def test_fused_map_has_the_dimensions_of_the_consumer():
    # a 2-d producer read by a 3-d consumer
    result = fused_map(
        AffineMap(2, 0, (d(1),)), IDENTITY, AffineMap(3, 0, (d(0), d(2)))
    )
    assert result == AffineMap(3, 0, (d(2),))


def pair(name, producer, consumer):
    """Two generics of a generalized program, by the names of their results."""
    module = transformed(PROGRAMS[name], GENERALIZE)
    by_name = {op.results[0].name_hint: op for op in generics(module)}
    # keep the module alive: the ops belong to it
    return module, by_name[producer], by_name[consumer]


@pytest.mark.parametrize(
    "name, producer, consumer, expected",
    [
        ("broadcast into add", "bc", "r", True),
        ("add into max", "s", "r", True),
        ("result used twice", "s", "t", False),  # %s has another use
        ("matmul into max", "m", "r", False),  # the producer has a reduction
        ("bias, matmul", "bc", "r", True),
    ],
)
def test_can_fuse(name, producer, consumer, expected):
    _module, p, c_ = pair(name, producer, consumer)
    assert can_fuse(p, c_) is expected


def test_cannot_fuse_into_a_reduction():
    # x + y would be recomputed for every k
    text = function(
        f"%s = algeco.add %x, %y : {M}\n"
        f"%r = algeco.matmul %s, %w : ({M}, tensor<8x8xf32>) -> {M}"
    )
    module = transformed(text, GENERALIZE)
    add, _fill, matmul = generics(module)
    assert can_fuse(add, matmul) is False


def test_cannot_fuse_a_producer_that_feeds_outs():
    module = transformed(PROGRAMS["matmul, bias"], GENERALIZE)
    fill, matmul, *_ = generics(module)
    assert can_fuse(fill, matmul) is False


ELEMENTWISE = [
    "broadcast into add",
    "broadcast of a scalar into max",
    "add into max",
    "both inputs",
    "a chain",
]


@pytest.mark.parametrize("name", ELEMENTWISE)
def test_elementwise_ops_fuse_into_one_generic(name):
    module = transformed(PROGRAMS[name], FUSE)
    (generic,) = generics(module)
    assert all(t == "parallel" for t in generic.iterators())


@pytest.mark.parametrize("name", ELEMENTWISE)
def test_elementwise_fusion_is_bit_identical(name):
    expected = interpret(parse(PROGRAMS[name]), *arguments())
    result = interpret(transformed(PROGRAMS[name], FUSE), *arguments())
    assert np.array_equal(bits(result), bits(expected))


def test_fused_op_reads_the_inputs_of_the_producer():
    (generic,) = generics(transformed(PROGRAMS["a chain"], FUSE))
    assert [v.name_hint for v in generic.inputs] == ["x", "b", "z"]
    assert generic.maps()[:3] == [
        IDENTITY,
        AffineMap(2, 0, (d(1),)),
        AffineMap(2, 0, ()),
    ]


def test_a_result_with_two_uses_is_not_fused():
    module = transformed(PROGRAMS["result used twice"], FUSE)
    # %s stays; %t (one use) is fused into %r
    assert len(generics(module)) == 2
    expected = interpret(parse(PROGRAMS["result used twice"]), *arguments())
    assert np.array_equal(bits(interpret(module, *arguments())), bits(expected))


# ---------------------------------------------------------------------------
# Bias folding
# ---------------------------------------------------------------------------


def test_matchers_on_the_generalized_matmul_and_add():
    module = transformed(PROGRAMS["matmul, bias"], GENERALIZE)
    fill, matmul, broadcast, add = generics(module)
    assert is_zero_fill(fill) and not is_zero_fill(broadcast)
    assert is_sum(matmul) and not is_sum(add) and not is_sum(fill)
    assert is_elementwise_add(add) and not is_elementwise_add(matmul)


def test_max_is_not_an_elementwise_add():
    module = transformed(PROGRAMS["matmul into max"], GENERALIZE)
    assert not is_elementwise_add(generics(module)[-1])


@pytest.mark.parametrize("name", ["matmul, bias", "bias, matmul"])
def test_the_bias_becomes_the_initial_value_of_the_matmul(name):
    module = transformed(PROGRAMS[name], FUSE)
    broadcast, matmul = generics(module)
    assert matmul.iterators() == ["parallel", "parallel", "reduction"]
    assert matmul.output is broadcast.result
    assert [v.name_hint for v in matmul.inputs] == ["x", "w"]


def test_a_full_tensor_becomes_the_initial_value():
    (matmul,) = generics(transformed(PROGRAMS["matmul, full tensor"], FUSE))
    assert matmul.output.name_hint == "y"


@pytest.mark.parametrize(
    "name", ["matmul, bias", "bias, matmul", "matmul, full tensor", "layer"]
)
def test_bias_folding_is_close_but_reorders_the_additions(name):
    expected = interpret(parse(PROGRAMS[name]), *arguments())
    result = interpret(transformed(PROGRAMS[name], FUSE), *arguments())
    assert np.allclose(result, expected, rtol=1e-5, atol=1e-5)
    assert not np.array_equal(bits(result), bits(expected))


def test_a_matmul_with_another_use_keeps_its_fill():
    module = transformed(PROGRAMS["matmul used twice"], FUSE)
    expected = interpret(parse(PROGRAMS["matmul used twice"]), *arguments())
    # nothing folds, so nothing is reordered
    assert np.array_equal(bits(interpret(module, *arguments())), bits(expected))


def test_a_nonzero_fill_is_not_folded():
    text = f"""
    func.func @f(%x: {M}, %y: {M}) -> {M} {{
      %e = tensor.empty() : {M}
      %one = algeco.generic outs(%e : {M})
          attributes {{indexing_maps = [affine_map<(i, j) -> (i, j)>],
                      iterator_types = ["parallel", "parallel"]}} {{
      ^bb0(%o: f32):
        %c = arith.constant 1.0 : f32
        algeco.yield %c : f32
      }} -> {M}
      %m = algeco.generic ins(%x : {M}) outs(%one : {M})
          attributes {{indexing_maps = [affine_map<(i, j) -> (i, j)>,
                                       affine_map<(i, j) -> (i, j)>],
                      iterator_types = ["parallel", "parallel"]}} {{
      ^bb0(%a: f32, %acc: f32):
        %s = arith.addf %acc, %a : f32
        algeco.yield %s : f32
      }} -> {M}
      %r = algeco.add %m, %y : {M}
      func.return %r : {M}
    }}"""
    x, y = rand(4, 8, seed=1), rand(4, 8, seed=2)
    expected = interpret(parse(text), x, y)
    result = interpret(transformed(text, FUSE), x, y)
    assert np.array_equal(bits(result), bits(expected))
    assert np.array_equal(bits(result), bits(np.float32(1) + x + y))


def test_fusion_is_exact_on_integers():
    text = PROGRAMS["matmul, bias"].replace("f32", "i32")
    rng = np.random.default_rng(0)
    x, w, b = (rng.integers(-9, 9, s, dtype=np.int32) for s in [(4, 8), (8, 8), (8,)])
    module = transformed(text, FUSE)
    assert len(generics(module)) == 2
    y, z = np.zeros((4, 8), np.int32), np.int32(0)  # unused arguments
    assert np.array_equal(interpret(module, x, y, w, b, z), x @ w + b)


# ---------------------------------------------------------------------------
# The whole pipeline
# ---------------------------------------------------------------------------

W1, B1, W2, B2 = rand(16, 32, seed=1), rand(32, seed=2), rand(32, 5, seed=3), rand(5)
PIPELINE = (
    "canonicalize,algeco-generalize,algeco-fuse,dce,"
    "algeco-bufferize,algeco-lower-to-loops"
)


def mlp(x):
    return relu(x @ W1 + B1) @ W2 + B2


def test_the_fused_layer_has_three_generics():
    module = transformed(PROGRAMS["layer"], FUSE)
    broadcast, matmul, maximum = generics(module)
    assert matmul.output is broadcast.result
    assert maximum.inputs[0] is matmul.result
    assert maximum.inputs[1].name_hint == "z"


def test_the_fused_mlp_compiles_and_is_close_to_task_1():
    x = rand(8, 16, seed=4)
    fused = algeco.jit(mlp, frontend="algeco", passes=PIPELINE)
    assert np.allclose(fused(x), algeco.jit(mlp)(x), rtol=1e-5, atol=1e-5)


def test_the_fused_mlp_needs_fewer_buffers():
    x = rand(8, 16, seed=4)

    def allocations(passes):
        module = algeco.jit(mlp, frontend="algeco", passes=passes).compile(x).module
        return sum(isinstance(op, memref.AllocOp) for op in module.walk())

    unfused = PIPELINE.replace("algeco-fuse,dce,", "")
    assert allocations(PIPELINE) < allocations(unfused)

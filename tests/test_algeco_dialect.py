"""Task 2, part 1: the `algeco` dialect, its emitter and the interpreter.

Run with `pixi run test -m task2_part1`.
"""

import numpy as np
import pytest
from xdsl.dialects.builtin import IndexType, TensorType, f32, f64, i32
from xdsl.ir import Block
from xdsl.utils.exceptions import VerifyException

import algeco
from algeco.context import make_context
from algeco.dialects.algeco import AddOp, BroadcastOp, MatmulOp, MaxOp
from algeco.frontend import relu
from algeco.frontend.emit_algeco import AlgecoEmitter
from algeco.interpret import interpret
from algeco.pipeline import parse_module, run_passes, to_text
from algeco.scalar import maximumf

pytestmark = pytest.mark.task2_part1


def values(*shapes, element=f32):
    """Block arguments of the given tensor shapes, to build ops on."""
    return Block(arg_types=[TensorType(element, s) for s in shapes]).args


def rand(*shape):
    return np.random.default_rng(len(shape)).standard_normal(shape, dtype=np.float32)


# ---------------------------------------------------------------------------
# The operations
# ---------------------------------------------------------------------------


def test_matmul_result_shape():
    a, b = values((2, 3), (3, 4))
    op = MatmulOp(a, b)
    op.verify()
    assert op.result.type == TensorType(f32, (2, 4))


def test_matmul_rejects_inner_dimension_mismatch():
    a, b = values((2, 3), (4, 5))
    op = MatmulOp.create(operands=[a, b], result_types=[TensorType(f32, (2, 5))])
    with pytest.raises(VerifyException, match="mismatch"):
        op.verify()


def test_matmul_rejects_wrong_result_shape():
    a, b = values((2, 3), (3, 4))
    op = MatmulOp.create(operands=[a, b], result_types=[TensorType(f32, (4, 2))])
    with pytest.raises(VerifyException):
        op.verify()


def test_matmul_rejects_non_matrices():
    a, b = values((2, 3, 4), (3, 5))
    op = MatmulOp.create(operands=[a, b], result_types=[TensorType(f32, (2, 5))])
    with pytest.raises(VerifyException):
        op.verify()


@pytest.mark.parametrize(
    "source, target",
    [
        ((4,), (2, 4)),
        ((), (2, 4)),
        ((1, 4), (2, 4)),
        ((2, 1), (2, 4)),
        ((2, 4), (2, 4)),
    ],
)
def test_broadcast_accepts_numpy_rules(source, target):
    (a,) = values(source)
    BroadcastOp(a, target).verify()


@pytest.mark.parametrize(
    "source, target", [((3,), (2, 4)), ((2,), (2, 4)), ((2, 4), (4,)), ((3, 4), (2, 4))]
)
def test_broadcast_rejects_incompatible_shapes(source, target):
    (a,) = values(source)
    with pytest.raises(VerifyException):
        BroadcastOp(a, target).verify()


@pytest.mark.parametrize("element", [f64, i32])
@pytest.mark.parametrize("op", [AddOp, MaxOp])
def test_ops_work_on_any_float_or_integer_type(op, element):
    a, b = values((2,), (2,), element=element)
    op(a, b).verify()


def test_matmul_on_integers():
    a, b = values((2, 3), (3, 4), element=i32)
    op = MatmulOp(a, b)
    op.verify()
    assert op.result.type == TensorType(i32, (2, 4))


def test_operands_must_have_the_same_element_type():
    a, b = values((2, 3), (3, 4), element=f32)
    (c,) = values((3, 4), element=f64)
    op = MatmulOp.create(operands=[a, c], result_types=[TensorType(f32, (2, 4))])
    with pytest.raises(VerifyException):
        op.verify()


def test_element_type_must_be_numeric():
    (a,) = values((2,), element=IndexType())
    with pytest.raises(VerifyException):
        BroadcastOp(a, (3, 2)).verify()


def test_the_dialect_round_trips():
    text = """
    func.func @f(%x: tensor<2x3xf32>, %w: tensor<3x4xf32>, %b: tensor<4xf32>)
        -> tensor<2x4xf32> {
      %0 = algeco.matmul %x, %w
             : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
      %1 = algeco.broadcast %b : tensor<4xf32> -> tensor<2x4xf32>
      %2 = algeco.add %0, %1 : tensor<2x4xf32>
      %3 = algeco.max %2, %1 : tensor<2x4xf32>
      func.return %3 : tensor<2x4xf32>
    }
    """
    module = parse_module(make_context(), text)
    module.verify()
    assert to_text(parse_module(make_context(), to_text(module))) == to_text(module)


# ---------------------------------------------------------------------------
# The emitter
# ---------------------------------------------------------------------------

W1, B1, W2, B2 = rand(16, 32), rand(32), rand(32, 10), rand(10)


@algeco.jit
def mlp(x):
    return relu(x @ W1 + B1) @ W2 + B2


def emit(f, *shapes):
    params, result = f.expr(*shapes)
    return AlgecoEmitter().emit_module(f.name, params, result)


def test_mlp_emits_one_op_per_node():
    module = emit(mlp, (8, 16))
    names = [op.name for op in module.walk() if op.name.startswith("algeco.")]
    assert names == [
        "algeco.matmul",
        "algeco.broadcast",
        "algeco.add",
        "algeco.broadcast",
        "algeco.max",
        "algeco.matmul",
        "algeco.broadcast",
        "algeco.add",
    ]


def test_mlp_is_bit_identical_to_the_compiled_loops():
    x = rand(8, 16)
    ours = interpret(emit(mlp, x.shape), x)
    assert np.array_equal(ours.view(np.uint32), mlp(x).view(np.uint32))


def test_equal_constants_are_emitted_once():
    @algeco.jit
    def twice(x):
        return relu(relu(x))

    module = emit(twice, (2, 3))
    constants = [op for op in module.walk() if op.name == "arith.constant"]
    assert len(constants) == 1


def test_returning_an_input_needs_no_op():
    @algeco.jit
    def identity(x):
        return x

    module = emit(identity, (2, 3))
    x = rand(2, 3)
    assert np.array_equal(interpret(module, x), x)


# ---------------------------------------------------------------------------
# The interpreter
# ---------------------------------------------------------------------------


def test_maximumf_like_arith():
    a = np.array([-0.0, 0.0, np.nan, 1.0], dtype=np.float32)
    b = np.array([0.0, -0.0, 1.0, np.nan], dtype=np.float32)
    r = maximumf(a, b)
    assert not np.signbit(r[0]) and not np.signbit(r[1])
    assert np.isnan(r[2]) and np.isnan(r[3])


# ---------------------------------------------------------------------------
# Constant folding (more cases in filecheck/algeco/canonicalize.mlir)
# ---------------------------------------------------------------------------


def test_constant_folding_works_on_integers():
    text = """
    func.func @f() -> tensor<3xi32> {
      %a = arith.constant dense<[1, -5, 7]> : tensor<3xi32>
      %b = arith.constant dense<[2, -6, 7]> : tensor<3xi32>
      %0 = algeco.max %a, %b : tensor<3xi32>
      func.return %0 : tensor<3xi32>
    }
    """
    module = parse_module(make_context(), text)
    run_passes(make_context(), module, "canonicalize")
    assert "dense<[2, -5, 7]> : tensor<3xi32>" in to_text(module)
    assert "algeco.max" not in to_text(module)


# ---------------------------------------------------------------------------
# `algeco.jit(frontend="algeco")`
# ---------------------------------------------------------------------------


def test_jit_with_the_algeco_frontend_is_interpreted_on_tensors():
    w, b = rand(16, 8), rand(8)

    def layer(x):
        return relu(x @ w + b)

    x = rand(4, 16)
    on_tensors = algeco.jit(layer, frontend="algeco", passes="canonicalize")
    assert "algeco.matmul" in on_tensors.mlir(x)
    assert on_tensors.compile(x).function is None  # nothing was compiled
    assert np.array_equal(on_tensors(x), algeco.jit(layer)(x))


def test_jit_rejects_an_unknown_frontend():
    with pytest.raises(ValueError, match="unknown frontend"):
        algeco.jit(lambda x: x, frontend="tensors")

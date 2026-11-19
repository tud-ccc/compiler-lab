"""Task 2, part 3: `algeco-bufferize`.

Run with `pixi run test -m task2_part3`.
"""

import numpy as np
import pytest
from loops import nests
from xdsl.dialects import func, memref
from xdsl.dialects.builtin import MemRefType, TensorType

import algeco
from algeco.backend import CompiledFunction, build_shared_library
from algeco.context import make_context
from algeco.dialects.algeco import GenericOp
from algeco.frontend import relu
from algeco.frontend.emit_algeco import AlgecoEmitter
from algeco.interpret import interpret
from algeco.pipeline import parse_module, run_passes, to_llvm_ir
from algeco.transforms.bufferize import can_write_in_place, result_destination

pytestmark = pytest.mark.task2_part3


def parse(text):
    return parse_module(make_context(), text)


def rand(*shape, seed=0):
    return np.random.default_rng(seed).standard_normal(shape, dtype=np.float32)


def bits(a):
    return np.asarray(a, dtype=np.float32).view(np.uint32)


def bufferized(text, passes="algeco-bufferize"):
    module = parse(text)
    run_passes(make_context(), module, passes)
    module.verify()
    return module


def ops(module, kind):
    return [op for op in module.walk() if isinstance(op, kind)]


def run_compiled(module, *arrays, out_shape):
    library = build_shared_library(to_llvm_ir(module))
    function = CompiledFunction(library, "f", len(arrays) + 1)
    out = np.empty(out_shape, dtype=np.float32)
    function(*arrays, out)
    return out


T = "tensor<4x8xf32>"
IDENTITY = "affine_map<(i, j) -> (i, j)>"


def generic(ins, outs, result, body):
    return f"""{result} = algeco.generic ins({ins} : {T}) outs({outs} : {T})
          attributes {{indexing_maps = [{IDENTITY}, {IDENTITY}],
                      iterator_types = ["parallel", "parallel"]}} {{
      ^bb0(%a: f32, %o: f32):
        {body}
      }} -> tensor<4x8xf32>"""


def add(ins, outs, result="%r"):
    """Elementwise ins + outs: reads `outs`."""
    return generic(
        ins, outs, result, "%s = arith.addf %a, %o : f32\n algeco.yield %s : f32"
    )


def double(ins, outs, result="%r"):
    """Elementwise ins + ins: ignores `outs`."""
    return generic(
        ins, outs, result, "%s = arith.addf %a, %a : f32\n algeco.yield %s : f32"
    )


def function(body, returned="%r"):
    """A function on two 4x8 tensors, %x and %y, around `body`."""
    return f"""
    func.func @f(%x: tensor<4x8xf32>, %y: tensor<4x8xf32>) -> tensor<4x8xf32> {{
      %c = arith.constant dense<1.5> : tensor<4x8xf32>
      {body}
      func.return {returned} : tensor<4x8xf32>
    }}"""


EMPTY = "%e = tensor.empty() : tensor<4x8xf32>"
CASES = {
    "into an empty tensor": function(f"{EMPTY}\n {double('%x', '%e')}"),
    "a chain in one buffer": function(
        f"{EMPTY}\n {double('%x', '%e', '%p')}\n {add('%y', '%p', '%q')}\n"
        f"{add('%x', '%q')}"
    ),
    "outs is an argument": function(add("%x", "%y")),
    "outs is a constant": function(add("%x", "%c")),
    "outs is used later": function(
        f"{EMPTY}\n {double('%x', '%e', '%p')}\n {add('%y', '%p', '%q')}\n"
        f"{add('%p', '%q')}"
    ),
    "outs is also an input": function(
        f"{EMPTY}\n {double('%x', '%e', '%p')}\n {add('%p', '%p')}"
    ),
    "the result is used twice": function(
        f"{EMPTY}\n %e2 = tensor.empty() : tensor<4x8xf32>\n"
        f"{double('%x', '%e', '%p')}\n {double('%p', '%e2', '%q')}",
        returned="%p",
    ),
    "an argument is returned": function("", returned="%y"),
    "a constant is returned": function("", returned="%c"),
}


def generics(text):
    module = parse(text)
    return {op.results[0].name_hint: op for op in ops(module, GenericOp)}


# ---------------------------------------------------------------------------
# The in-place decision
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, result, expected",
    [
        ("into an empty tensor", "r", True),
        ("a chain in one buffer", "q", True),  # outs is the result of a generic
        ("outs is an argument", "r", False),
        ("outs is a constant", "r", False),
        ("outs is used later", "q", False),
        ("outs is also an input", "r", False),
    ],
)
def test_can_write_in_place(name, result, expected):
    assert can_write_in_place(generics(CASES[name])[result]) is expected


def returned(text):
    (return_op,) = ops(parse(text), func.ReturnOp)
    return return_op.arguments[0]


@pytest.mark.parametrize("name", ["into an empty tensor", "a chain in one buffer"])
def test_result_destination_is_the_empty_tensor_of_the_chain(name):
    destination = result_destination(returned(CASES[name]))
    assert destination is not None and destination.name_hint == "e"


@pytest.mark.parametrize(
    "name",
    ["outs is an argument", "outs is used later", "an argument is returned"],
)
def test_result_destination_is_none_without_an_empty_tensor(name):
    assert result_destination(returned(CASES[name])) is None


# ---------------------------------------------------------------------------
# The pass
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", CASES)
def test_no_tensor_remains(name):
    module = bufferized(CASES[name])
    for op in module.walk():
        for value in (*op.operands, *op.results):
            assert not isinstance(value.type, TensorType), op


@pytest.mark.parametrize("name", CASES)
def test_the_function_writes_into_out(name):
    (function,) = ops(bufferized(CASES[name]), func.FuncOp)
    assert not function.function_type.outputs.data
    assert all(isinstance(arg.type, MemRefType) for arg in function.args)
    assert [arg.name_hint for arg in function.args] == ["x", "y", "out"]


@pytest.mark.parametrize("name", CASES)
def test_every_allocation_is_freed_once(name):
    module = bufferized(CASES[name])
    allocated = [op.memref for op in ops(module, memref.AllocOp)]
    freed = [op.memref for op in ops(module, memref.DeallocOp)]
    assert sorted(map(id, allocated)) == sorted(map(id, freed))


@pytest.mark.parametrize(
    "name, allocations",
    [
        ("into an empty tensor", 0),  # the empty tensor is %out
        ("a chain in one buffer", 0),  # the whole chain is built in %out
        ("outs is an argument", 1),  # a copy of the argument
    ],
)
def test_number_of_allocations(name, allocations):
    assert len(ops(bufferized(CASES[name]), memref.AllocOp)) == allocations


def test_in_place_generics_are_not_copied():
    module = bufferized(CASES["a chain in one buffer"])
    outputs = [op.output.name_hint for op in ops(module, GenericOp)]
    assert outputs == ["out", "out", "out"]


def test_constants_become_read_only_globals():
    module = bufferized(CASES["outs is a constant"])
    (global_op,) = ops(module, memref.GlobalOp)
    assert global_op.constant is not None
    (get,) = ops(module, memref.GetGlobalOp)
    assert get.properties["name"].root_reference == global_op.sym_name


def test_named_ops_are_rejected():
    text = function("%r = algeco.add %x, %y : tensor<4x8xf32>")
    with pytest.raises(ValueError, match="algeco-generalize"):
        bufferized(text)


# ---------------------------------------------------------------------------
# Same results as on values, compiled
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", CASES)
def test_bufferized_code_computes_the_same_values(name):
    x, y = rand(4, 8, seed=1), rand(4, 8, seed=2)
    expected = interpret(parse(CASES[name]), x, y)
    module = bufferized(CASES[name], "algeco-bufferize,algeco-lower-to-loops")
    out = run_compiled(module, x, y, out_shape=(4, 8))
    assert np.array_equal(bits(out), bits(expected))


@pytest.mark.parametrize("name", CASES)
def test_arguments_are_not_written(name):
    x, y = rand(4, 8, seed=1), rand(4, 8, seed=2)
    module = bufferized(CASES[name], "algeco-bufferize,algeco-lower-to-loops")
    run_compiled(module, x, y, out_shape=(4, 8))
    assert np.array_equal(x, rand(4, 8, seed=1))
    assert np.array_equal(y, rand(4, 8, seed=2))


# ---------------------------------------------------------------------------
# The whole pipeline: from the expression tree to compiled code
# ---------------------------------------------------------------------------

PIPELINE = "canonicalize,algeco-generalize,algeco-bufferize,algeco-lower-to-loops"
W1, B1, W2, B2 = rand(16, 32, seed=1), rand(32, seed=2), rand(32, 5, seed=3), rand(5)


@algeco.jit
def mlp(x):
    return relu(x @ W1 + B1) @ W2 + B2


def compiled_mlp(passes):
    params, result = mlp.expr((8, 16))
    module = AlgecoEmitter().emit_module("f", params, result)
    run_passes(make_context(), module, passes)
    module.verify()
    return module


def test_the_mlp_compiles_and_is_bit_identical_to_task_1():
    x = rand(8, 16, seed=4)
    out = run_compiled(compiled_mlp(PIPELINE), x, out_shape=(8, 5))
    assert np.array_equal(bits(out), bits(mlp(x)))


def test_the_mlp_uses_the_buffers_of_task_1():
    module = compiled_mlp(PIPELINE)
    # the same nests and buffers as the LoopEmitter
    assert nests(module) == nests(mlp.emit(rand(8, 16)))
    assert len(ops(module, memref.AllocOp)) == len(
        ops(mlp.emit(rand(8, 16)), memref.AllocOp)
    )


@pytest.mark.task1
def test_loop_fusion_fuses_the_bufferized_mlp():
    x = rand(8, 16, seed=4)
    module = compiled_mlp(PIPELINE + ",algeco-fuse-loops")
    assert nests(module) == [["i"]]
    out = run_compiled(module, x, out_shape=(8, 5))
    assert np.array_equal(bits(out), bits(mlp(x)))

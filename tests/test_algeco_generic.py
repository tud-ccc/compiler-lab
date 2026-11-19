"""Task 2, part 2: `algeco.generic`, `algeco-generalize`, `algeco-lower-to-loops`.

Run with `pixi run test -m task2_part2`.
"""

import re

import numpy as np
import pytest
from loops import nests
from xdsl.dialects import memref, scf
from xdsl.ir.affine import AffineExpr, AffineMap
from xdsl.utils.exceptions import VerifyException

import algeco
from algeco.backend import CompiledFunction, build_shared_library, lower_to_llvm_ir
from algeco.backend.tools import run_tool
from algeco.context import make_context
from algeco.dialects.algeco import GenericOp
from algeco.frontend import relu
from algeco.frontend.emit_algeco import AlgecoEmitter
from algeco.interpret import interpret
from algeco.pipeline import parse_module, run_passes, to_llvm_ir, to_text
from algeco.transforms.generalize import broadcast_map

pytestmark = pytest.mark.task2_part2


def parse(text):
    return parse_module(make_context(), text)


def rand(*shape, seed=0):
    return np.random.default_rng(seed).standard_normal(shape, dtype=np.float32)


def bits(a):
    return np.asarray(a, dtype=np.float32).view(np.uint32)


def generic(
    ins="%x, %y : tensor<4x8xf32>, tensor<4x8xf32>",
    outs="%e : tensor<4x8xf32>",
    maps="(i, j) -> (i, j), (i, j) -> (i, j), (i, j) -> (i, j)",
    iterators='"parallel", "parallel"',
    args="%a: f32, %b: f32, %o: f32",
    body="%s = arith.addf %a, %b : f32\n algeco.yield %s : f32",
    result="-> tensor<4x8xf32>",
    params="%x: tensor<4x8xf32>, %y: tensor<4x8xf32>, %m: memref<4x8xf32>",
):
    """A function around one `algeco.generic`, by default an elementwise add."""
    maps = ", ".join(f"affine_map<{m}>" for m in re.split(r", (?=\()", maps))
    ins = f"ins({ins})" if ins else ""
    bind = "%r = " if result else ""
    return f"""
    func.func @f({params}) {{
      %e = tensor.empty() : tensor<4x8xf32>
      {bind}algeco.generic {ins} outs({outs})
          attributes {{indexing_maps = [{maps}], iterator_types = [{iterators}]}} {{
      ^bb0({args}):
        {body}
      }} {result}
      func.return
    }}"""


# ---------------------------------------------------------------------------
# The operation and its verifier
# ---------------------------------------------------------------------------

VALID = {
    "elementwise add": generic(),
    "fill (no inputs)": generic(
        ins="",
        maps="(i, j) -> (i, j)",
        args="%o: f32",
        body="%z = arith.constant 0.0 : f32\n algeco.yield %z : f32",
    ),
    "matmul": generic(
        ins="%x, %w : tensor<4x3xf32>, tensor<3x8xf32>",
        maps="(i, j, k) -> (i, k), (i, j, k) -> (k, j), (i, j, k) -> (i, j)",
        iterators='"parallel", "parallel", "reduction"',
        body="%p = arith.mulf %a, %b : f32\n %s = arith.addf %o, %p : f32\n"
        " algeco.yield %s : f32",
        params="%x: tensor<4x3xf32>, %w: tensor<3x8xf32>",
    ),
    "bias broadcast": generic(
        ins="%b : tensor<8xf32>",
        maps="(i, j) -> (j), (i, j) -> (i, j)",
        args="%a: f32, %o: f32",
        body="algeco.yield %a : f32",
        params="%b: tensor<8xf32>",
    ),
    "scalar broadcast": generic(
        ins="%z : tensor<f32>",
        maps="(i, j) -> (), (i, j) -> (i, j)",
        args="%a: f32, %o: f32",
        body="algeco.yield %a : f32",
        params="%z: tensor<f32>",
    ),
    "size-1 dimension (constant in a map)": generic(
        ins="%c : tensor<4x1xf32>",
        maps="(i, j) -> (i, 0), (i, j) -> (i, j)",
        args="%a: f32, %o: f32",
        body="algeco.yield %a : f32",
        params="%c: tensor<4x1xf32>",
    ),
    "transpose (permuted output map)": generic(
        ins="%x : tensor<8x4xf32>",
        maps="(i, j) -> (j, i), (i, j) -> (i, j)",
        args="%a: f32, %o: f32",
        body="algeco.yield %a : f32",
        params="%x: tensor<8x4xf32>",
    ),
    "on buffers, without a result": generic(
        ins="%m : memref<4x8xf32>",
        outs="%m : memref<4x8xf32>",
        maps="(i, j) -> (i, j), (i, j) -> (i, j)",
        args="%a: f32, %o: f32",
        body="%s = arith.addf %a, %o : f32\n algeco.yield %s : f32",
        result="",
    ),
}


@pytest.mark.parametrize("name", VALID)
def test_valid_generic_ops_verify(name):
    module = parse(VALID[name])
    module.verify()


def test_scalars_from_above_are_allowed():
    text = generic(params="%x: tensor<4x8xf32>, %y: tensor<4x8xf32>, %k: f32")
    text = text.replace("arith.addf %a, %b", "arith.addf %a, %k")
    parse(text).verify()


INVALID = {
    "too few indexing maps": generic(maps="(i, j) -> (i, j), (i, j) -> (i, j)"),
    "unknown iterator type": generic(iterators='"parallel", "window"'),
    "map with the wrong number of dimensions": generic(
        maps="(i, j) -> (i, j), (i, j) -> (i, j), (i, j, k) -> (i, j)"
    ),
    "map results do not match the operand's rank": generic(
        maps="(i, j) -> (i), (i, j) -> (i, j), (i, j) -> (i, j)"
    ),
    "map result is neither a dimension nor a constant": generic(
        maps="(i, j) -> (i + j, j), (i, j) -> (i, j), (i, j) -> (i, j)"
    ),
    "constant out of bounds": generic(
        maps="(i, j) -> (i, 8), (i, j) -> (i, j), (i, j) -> (i, j)"
    ),
    "operands disagree on a dimension's size": generic(
        ins="%x, %y : tensor<4x8xf32>, tensor<8x8xf32>",
        params="%x: tensor<4x8xf32>, %y: tensor<8x8xf32>",
    ),
    "a dimension without a size": generic(
        maps="(i, j, k) -> (i, j), (i, j, k) -> (i, j), (i, j, k) -> (i, j)",
        iterators='"parallel", "parallel", "reduction"',
    ),
    "output map without a parallel dimension": generic(
        ins="%x : tensor<4x8xf32>",
        outs="%e2 : tensor<4xf32>",
        maps="(i, j) -> (i, j), (i, j) -> (i)",
        args="%a: f32, %o: f32",
        body="algeco.yield %a : f32",
        result="-> tensor<4xf32>",
        params="%x: tensor<4x8xf32>, %e2: tensor<4xf32>",
    ),
    "output map with a reduction dimension": generic(
        iterators='"parallel", "reduction"',
    ),
    "output map with a constant": generic(
        ins="%x : tensor<4x8xf32>",
        outs="%e2 : tensor<4x1xf32>",
        maps="(i, j) -> (i, j), (i, j) -> (i, 0)",
        args="%a: f32, %o: f32",
        body="algeco.yield %a : f32",
        result="-> tensor<4x1xf32>",
        params="%x: tensor<4x8xf32>, %e2: tensor<4x1xf32>",
    ),
    "tensors and memrefs mixed": generic(
        ins="%x, %m : tensor<4x8xf32>, memref<4x8xf32>",
    ),
    "no result on tensors": generic(result=""),
    "a result on memrefs": generic(
        ins="%m, %m : memref<4x8xf32>, memref<4x8xf32>",
        outs="%m : memref<4x8xf32>",
        result="-> tensor<4x8xf32>",
    ),
    "a block argument missing": generic(args="%a: f32, %b: f32"),
    "a block argument of the wrong type": generic(
        args="%a: f32, %b: f64, %o: f32", body="algeco.yield %a : f32"
    ),
    "yield of the wrong type": generic(
        body="%s = arith.constant 1 : i32\n algeco.yield %s : i32"
    ),
    "a tensor from above in the body": generic(
        body="%c0 = arith.constant 0 : index\n"
        " %v = tensor.extract %x[%c0, %c0] : tensor<4x8xf32>\n"
        " algeco.yield %v : f32"
    ),
}


@pytest.mark.parametrize("name", INVALID)
def test_verifier_rejects(name):
    module = parse(INVALID[name])
    with pytest.raises(VerifyException):
        module.verify()


def test_generic_round_trips():
    module = parse(VALID["matmul"])
    assert to_text(parse(to_text(module))) == to_text(module)


def test_loop_sizes_come_from_the_operands():
    module = parse(VALID["matmul"])
    (op,) = [op for op in module.walk() if isinstance(op, GenericOp)]
    assert op.loop_sizes() == (4, 8, 3)


# ---------------------------------------------------------------------------
# Generalization
# ---------------------------------------------------------------------------


def d(n):
    return AffineExpr.dimension(n)


def c(n):
    return AffineExpr.constant(n)


@pytest.mark.parametrize(
    "source, target, results",
    [
        ((256,), (8, 256), (d(1),)),
        ((), (8, 256), ()),
        ((8, 1), (8, 256), (d(0), c(0))),
        ((1, 256), (8, 256), (c(0), d(1))),
        ((8, 256), (8, 256), (d(0), d(1))),
        ((1,), (1,), (d(0),)),
        ((3, 1), (2, 3, 4), (d(1), c(0))),
    ],
)
def test_broadcast_map(source, target, results):
    assert broadcast_map(source, target) == AffineMap(len(target), 0, results)


NAMED = {
    "add": (
        "%r = algeco.add %a, %b : tensor<4x8xf32>",
        [(4, 8), (4, 8)],
    ),
    "max": (
        "%r = algeco.max %a, %b : tensor<4x8xf32>",
        [(4, 8), (4, 8)],
    ),
    "matmul": (
        "%r = algeco.matmul %a, %b : (tensor<4x16xf32>, tensor<16x8xf32>) "
        "-> tensor<4x8xf32>",
        [(4, 16), (16, 8)],
    ),
    "broadcast a row": (
        "%r = algeco.broadcast %a : tensor<8xf32> -> tensor<4x8xf32>",
        [(8,)],
    ),
    "broadcast a column": (
        "%r = algeco.broadcast %a : tensor<4x1xf32> -> tensor<4x8xf32>",
        [(4, 1)],
    ),
    "broadcast a scalar": (
        "%r = algeco.broadcast %a : tensor<f32> -> tensor<4x8xf32>",
        [()],
    ),
}


def named(name):
    op, shapes = NAMED[name]
    names = ["%a", "%b"]
    params = ", ".join(
        f"{n}: tensor<{'x'.join(map(str, s)) + 'x' if s else ''}f32>"
        for n, s in zip(names, shapes, strict=False)
    )
    text = f"""
    func.func @f({params}) -> tensor<4x8xf32> {{
      {op}
      func.return %r : tensor<4x8xf32>
    }}"""
    return parse(text), [rand(*s, seed=n) for n, s in enumerate(shapes)]


@pytest.mark.parametrize("name", NAMED)
def test_generalize_replaces_the_named_op(name):
    module, _ = named(name)
    run_passes(make_context(), module, "algeco-generalize")
    module.verify()
    ops = {op.name for op in module.walk()}
    assert not {"algeco.add", "algeco.max", "algeco.matmul", "algeco.broadcast"} & ops
    assert "algeco.generic" in ops


@pytest.mark.parametrize("name", NAMED)
def test_generalize_is_bit_identical(name):
    module, arrays = named(name)
    before = interpret(module, *arrays)
    run_passes(make_context(), module, "algeco-generalize")
    assert np.array_equal(bits(interpret(module, *arrays)), bits(before))


def test_generalized_matmul_starts_from_a_fill():
    module, _ = named("matmul")
    run_passes(make_context(), module, "algeco-generalize")
    fill, product = [op for op in module.walk() if isinstance(op, GenericOp)]
    assert not fill.inputs and product.output == fill.result
    assert product.iterators() == ["parallel", "parallel", "reduction"]


W1, B1, W2, B2 = rand(16, 32, seed=1), rand(32, seed=2), rand(32, 10, seed=3), rand(10)


@algeco.jit
def mlp(x):
    return relu(x @ W1 + B1) @ W2 + B2


def test_generalized_mlp_is_bit_identical_to_the_compiled_loops():
    x = rand(8, 16, seed=4)
    params, result = mlp.expr(x.shape)
    module = AlgecoEmitter().emit_module("mlp", params, result)
    run_passes(make_context(), module, "canonicalize,algeco-generalize")
    module.verify()
    assert np.array_equal(bits(interpret(module, x)), bits(mlp(x)))


INTEGER_MLP_LAYER = """
func.func @layer(%x: tensor<4x16xi32>, %w: tensor<16x8xi32>, %b: tensor<8xi32>)
    -> tensor<4x8xi32> {
  %zero = arith.constant dense<0> : tensor<i32>
  %0 = algeco.matmul %x, %w : (tensor<4x16xi32>, tensor<16x8xi32>) -> tensor<4x8xi32>
  %1 = algeco.broadcast %b : tensor<8xi32> -> tensor<4x8xi32>
  %2 = algeco.add %0, %1 : tensor<4x8xi32>
  %3 = algeco.broadcast %zero : tensor<i32> -> tensor<4x8xi32>
  %4 = algeco.max %2, %3 : tensor<4x8xi32>
  func.return %4 : tensor<4x8xi32>
}
"""


def integers(*shape, seed=0):
    return np.random.default_rng(seed).integers(-50, 50, shape, dtype=np.int32)


def test_generalize_works_on_integers():
    module = parse(INTEGER_MLP_LAYER)
    run_passes(make_context(), module, "algeco-generalize")
    module.verify()
    names = {op.name for op in module.walk()}
    assert {"arith.muli", "arith.addi", "arith.maxsi"} <= names
    assert not {"arith.mulf", "arith.addf", "arith.maximumf"} & names
    x, w, b = integers(4, 16, seed=1), integers(16, 8, seed=2), integers(8, seed=3)
    assert np.array_equal(interpret(module, x, w, b), np.maximum(x @ w + b, 0))


# ---------------------------------------------------------------------------
# Lowering to loops, on hand-written IR on buffers
# ---------------------------------------------------------------------------

# relu(x @ w + b), bufferized by hand.
LAYER = """
func.func @layer(%x: memref<8x16xf32>, %w: memref<16x32xf32>, %b: memref<32xf32>,
                 %out: memref<8x32xf32>) {
  %t = memref.alloc() : memref<8x32xf32>
  algeco.generic outs(%t : memref<8x32xf32>)
      attributes {indexing_maps = [affine_map<(i, j) -> (i, j)>],
                  iterator_types = ["parallel", "parallel"]} {
  ^bb0(%acc: f32):
    %zero = arith.constant 0.0 : f32
    algeco.yield %zero : f32
  }
  algeco.generic ins(%x, %w : memref<8x16xf32>, memref<16x32xf32>)
      outs(%t : memref<8x32xf32>)
      attributes {indexing_maps = [affine_map<(i, j, k) -> (i, k)>,
                                   affine_map<(i, j, k) -> (k, j)>,
                                   affine_map<(i, j, k) -> (i, j)>],
                  iterator_types = ["parallel", "parallel", "reduction"]} {
  ^bb0(%a: f32, %bb: f32, %acc: f32):
    %p = arith.mulf %a, %bb : f32
    %s = arith.addf %acc, %p : f32
    algeco.yield %s : f32
  }
  %u = memref.alloc() : memref<8x32xf32>
  algeco.generic ins(%t, %b : memref<8x32xf32>, memref<32xf32>)
      outs(%u : memref<8x32xf32>)
      attributes {indexing_maps = [affine_map<(i, j) -> (i, j)>,
                                   affine_map<(i, j) -> (j)>,
                                   affine_map<(i, j) -> (i, j)>],
                  iterator_types = ["parallel", "parallel"]} {
  ^bb0(%v: f32, %c: f32, %o: f32):
    %s = arith.addf %v, %c : f32
    algeco.yield %s : f32
  }
  algeco.generic ins(%u : memref<8x32xf32>) outs(%out : memref<8x32xf32>)
      attributes {indexing_maps = [affine_map<(i, j) -> (i, j)>,
                                   affine_map<(i, j) -> (i, j)>],
                  iterator_types = ["parallel", "parallel"]} {
  ^bb0(%v: f32, %o: f32):
    %zero = arith.constant 0.0 : f32
    %r = arith.maximumf %v, %zero : f32
    algeco.yield %r : f32
  }
  memref.dealloc %u : memref<8x32xf32>
  memref.dealloc %t : memref<8x32xf32>
  func.return
}
"""


@algeco.jit
def layer(x, w, b):
    return relu(x @ w + b)


def run_compiled(module, name, *arrays, out_shape):
    library = build_shared_library(to_llvm_ir(module))
    function = CompiledFunction(library, name, len(arrays) + 1)
    out = np.empty(out_shape, dtype=np.float32)
    function(*arrays, out)
    return out


def lowered(text, passes="algeco-lower-to-loops"):
    module = parse(text)
    run_passes(make_context(), module, passes)
    module.verify()
    return module


def test_lowering_leaves_no_generic():
    module = lowered(LAYER)
    assert not [op for op in module.walk() if isinstance(op, GenericOp)]


def test_lowering_gives_one_perfect_nest_per_generic():
    assert nests(lowered(LAYER)) == [
        ["i", "j"],
        ["i", "j", "k"],
        ["i", "j"],
        ["i", "j"],
    ]


def test_unused_operands_are_not_loaded():
    module = lowered(LAYER)
    loads = [
        op.memref.name_hint for op in module.walk() if isinstance(op, memref.LoadOp)
    ]
    # the fill and the elementwise ops never read their output
    assert sorted(loads) == sorted(["x", "w", "t", "t", "b", "u"])


def test_lowered_layer_is_bit_identical_to_the_loop_emitter():
    x, w, b = rand(8, 16, seed=5), rand(16, 32, seed=6), rand(32, seed=7)
    out = run_compiled(lowered(LAYER), "layer", x, w, b, out_shape=(8, 32))
    assert np.array_equal(bits(out), bits(layer(x, w, b)))


@pytest.mark.task1
@pytest.mark.parametrize(
    "passes, expected",
    [
        (
            "algeco-interchange,algeco-tile{sizes=4,8,16}",
            [["i", "j"], ["ii", "kk", "jj", "i0", "k0", "j0"], ["i", "j"], ["i", "j"]],
        ),
        ("algeco-fuse-loops", [["i", "j"]]),
    ],
)
def test_task1_passes_apply_to_the_lowered_loops(passes, expected):
    module = lowered(LAYER, f"algeco-lower-to-loops,{passes}")
    assert nests(module) == expected
    x, w, b = rand(8, 16, seed=5), rand(16, 32, seed=6), rand(32, seed=7)
    out = run_compiled(module, "layer", x, w, b, out_shape=(8, 32))
    assert np.array_equal(bits(out), bits(layer(x, w, b)))


COLUMN = """
func.func @column(%c: memref<4x1xf32>, %s: memref<f32>, %out: memref<4x8xf32>) {
  algeco.generic ins(%c, %s : memref<4x1xf32>, memref<f32>) outs(%out : memref<4x8xf32>)
      attributes {indexing_maps = [affine_map<(i, j) -> (i, 0)>,
                                   affine_map<(i, j) -> ()>,
                                   affine_map<(i, j) -> (i, j)>],
                  iterator_types = ["parallel", "parallel"]} {
  ^bb0(%a: f32, %b: f32, %o: f32):
    %r = arith.mulf %a, %b : f32
    algeco.yield %r : f32
  }
  func.return
}
"""


def test_constants_in_maps_are_lowered():
    c, s = rand(4, 1, seed=8), np.array(3.0, dtype=np.float32)
    out = run_compiled(lowered(COLUMN), "column", c, s, out_shape=(4, 8))
    assert np.array_equal(out, np.broadcast_to(c * s, (4, 8)))


SCALAR = """
func.func @scalar(%a: memref<f32>, %out: memref<f32>) {
  algeco.generic ins(%a : memref<f32>) outs(%out : memref<f32>)
      attributes {indexing_maps = [affine_map<() -> ()>, affine_map<() -> ()>],
                  iterator_types = []} {
  ^bb0(%x: f32, %o: f32):
    %r = arith.mulf %x, %x : f32
    algeco.yield %r : f32
  }
  func.return
}
"""


def test_a_generic_without_dimensions_needs_no_loop():
    module = lowered(SCALAR)
    assert not [op for op in module.walk() if isinstance(op, scf.ForOp)]
    out = run_compiled(module, "scalar", np.array(3.0, np.float32), out_shape=())
    assert out == 9.0


def test_lowering_works_on_integers():
    text = VALID["on buffers, without a result"].replace("f32", "i32")
    text = text.replace("arith.addf", "arith.addi")
    module = lowered(text)
    assert not [op for op in module.walk() if isinstance(op, GenericOp)]
    assert "arith.addi" in to_text(module)


def test_generics_on_tensors_are_left_alone():
    module = lowered(VALID["elementwise add"])
    assert [op for op in module.walk() if isinstance(op, GenericOp)]


# ---------------------------------------------------------------------------
# Cross-checks with upstream linalg (`mlir-opt`)
# ---------------------------------------------------------------------------


def to_linalg(module):
    run_passes(make_context(), module, "algeco-to-linalg")
    return to_text(module)


@pytest.mark.parametrize("name", VALID)
def test_linalg_accepts_our_generic_ops(name):
    run_tool("mlir-opt", [], to_linalg(parse(VALID[name])))


def test_linalg_accepts_the_generalized_mlp():
    params, result = mlp.expr((8, 16))
    module = AlgecoEmitter().emit_module("mlp", params, result)
    run_passes(make_context(), module, "canonicalize,algeco-generalize")
    run_tool("mlir-opt", [], to_linalg(module))


def test_upstream_lowering_agrees_with_ours():
    upstream = run_tool(
        "mlir-opt", ["--convert-linalg-to-loops"], to_linalg(parse(LAYER))
    ).decode()
    library = build_shared_library(lower_to_llvm_ir(upstream))
    x, w, b = rand(8, 16, seed=5), rand(16, 32, seed=6), rand(32, seed=7)
    theirs = np.empty((8, 32), dtype=np.float32)
    CompiledFunction(library, "layer", 4)(x, w, b, theirs)
    ours = run_compiled(lowered(LAYER), "layer", x, w, b, out_shape=(8, 32))
    assert np.array_equal(bits(ours), bits(theirs))

"""A NumPy interpreter for `algeco` on tensors.

It runs tensor-level IR before bufferization exists, for example
`interpret(module, x)`. It computes the same results as the compiled loops,
bit for bit, so tests can compare the two.
"""

import itertools
from collections.abc import Callable, Sequence

import numpy as np
from xdsl.dialects import arith, func
from xdsl.dialects.builtin import (
    DenseIntOrFPElementsAttr,
    FloatAttr,
    IntegerAttr,
    ModuleOp,
)
from xdsl.ir import Block, Operation, SSAValue
from xdsl.ir.affine import AffineDimExpr, AffineMap

from algeco.dialects.algeco import PARALLEL, GenericOp, YieldOp
from algeco.scalar import maximum_of_arrays, numpy_dtype

Env = dict[SSAValue, np.ndarray]


def interpret(module: ModuleOp, *arrays: np.ndarray) -> np.ndarray:
    """Run the (only) function of `module` on `arrays`; return its result."""
    (function,) = [op for op in module.ops if isinstance(op, func.FuncOp)]
    block = function.body.block
    if len(arrays) != len(block.args):
        raise ValueError(f"expected {len(block.args)} arguments, got {len(arrays)}")
    env: Env = {
        arg: np.asarray(a, dtype=numpy_dtype(arg.type.get_element_type()))
        for arg, a in zip(block.args, arrays, strict=True)
    }
    for op in block.ops:
        if isinstance(op, func.ReturnOp):
            return env[op.arguments[0]]
        inputs = [env[v] for v in op.operands]
        if isinstance(op, GenericOp):
            env[op.results[0]] = generic(op, env, *inputs)
            continue
        run = OPS.get(op.name)
        if run is None:
            raise NotImplementedError(f"the interpreter does not know '{op.name}'")
        env[op.results[0]] = run(op, *inputs)
    raise ValueError("the function has no func.return")


def constant(op: Operation) -> np.ndarray:
    assert isinstance(op, arith.ConstantOp)
    value = op.value
    if isinstance(value, FloatAttr | IntegerAttr):
        return numpy_dtype(value.type).type(value.value.data)
    if not isinstance(value, DenseIntOrFPElementsAttr):
        raise NotImplementedError(f"constant {value}")
    shape = value.get_shape()
    data = np.frombuffer(value.data.data, dtype=numpy_dtype(value.get_element_type()))
    if data.size == 1:
        return np.broadcast_to(data[0], shape).copy()
    return data.reshape(shape).copy()


def matmul(op: Operation, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Sum over k in order, one product at a time, in the operands' dtype."""
    acc = np.zeros((a.shape[0], b.shape[1]), dtype=np.result_type(a, b))
    for k in range(a.shape[1]):
        acc = acc + a[:, k : k + 1] * b[k : k + 1, :]
    return acc


def broadcast(op: Operation, a: np.ndarray) -> np.ndarray:
    return np.broadcast_to(a, op.results[0].type.get_shape()).copy()


def empty(type) -> np.ndarray:
    """Garbage that stands out: NaN for floats, the smallest integer for integers."""
    dtype = numpy_dtype(type.get_element_type())
    fill = np.nan if np.issubdtype(dtype, np.floating) else np.iinfo(dtype).min
    return np.full(type.get_shape(), fill, dtype=dtype)


def generic(op: GenericOp, env: Env, *operands: np.ndarray) -> np.ndarray:
    """Run a generic on tensors, vectorized over the parallel dimensions."""
    *inputs, out = operands
    sizes, maps = op.loop_sizes(), op.maps()
    parallel = [d for d, t in enumerate(op.iterators()) if t == PARALLEL]
    reduction = [d for d in range(len(sizes)) if d not in parallel]
    shape = tuple(sizes[d] for d in parallel)
    grids = dict(zip(parallel, np.indices(shape), strict=True))

    def gather(array: np.ndarray, m: AffineMap, at: dict[int, int]) -> np.ndarray:
        """array[m(ivs)] for all parallel ivs at once, the reduction ivs at `at`."""
        index = tuple(
            (grids[e.position] if e.position in grids else at[e.position])
            if isinstance(e, AffineDimExpr)
            else e.value
            for e in m.results
        )
        return np.broadcast_to(array[index], shape)

    acc = gather(out, maps[-1], {}).copy()
    for point in itertools.product(*(range(sizes[d]) for d in reduction)):
        at = dict(zip(reduction, point, strict=True))
        args = [gather(a, m, at) for a, m in zip(inputs, maps, strict=False)]
        acc = np.broadcast_to(body(op.body.block, [*args, acc], env), shape)

    result = out.copy()
    out_index = tuple(grids[e.position] for e in maps[-1].results)
    result[out_index] = acc
    return result


def body(block: Block, args: Sequence[np.ndarray], outer: Env) -> np.ndarray:
    """Run the body of a generic on arrays of elements; return the yielded one."""
    env: Env = {**outer, **dict(zip(block.args, args, strict=True))}
    for op in block.ops:
        if isinstance(op, YieldOp):
            return env[op.value]
        run = SCALAR_OPS.get(op.name)
        if run is None:
            raise NotImplementedError(f"the interpreter does not know '{op.name}'")
        env[op.results[0]] = run(op, *(env[v] for v in op.operands))
    raise ValueError("the body has no algeco.yield")


SCALAR_OPS: dict[str, Callable[..., np.ndarray]] = {
    "arith.constant": lambda op: constant(op),
    "arith.addf": lambda op, a, b: a + b,
    "arith.subf": lambda op, a, b: a - b,
    "arith.mulf": lambda op, a, b: a * b,
    "arith.divf": lambda op, a, b: a / b,
    "arith.maximumf": lambda op, a, b: maximum_of_arrays(a, b),
    "arith.addi": lambda op, a, b: a + b,
    "arith.subi": lambda op, a, b: a - b,
    "arith.muli": lambda op, a, b: a * b,
    "arith.maxsi": lambda op, a, b: np.maximum(a, b),
}


OPS: dict[str, Callable[..., np.ndarray]] = {
    "arith.constant": constant,
    "algeco.add": lambda op, a, b: a + b,
    "algeco.max": lambda op, a, b: maximum_of_arrays(a, b),
    "algeco.matmul": matmul,
    "algeco.broadcast": broadcast,
    "algeco.transpose": lambda op, a: np.transpose(a, op.perm()).copy(),
    "tensor.empty": lambda op: empty(op.results[0].type),
}

"""Scalar operations that work for any float or integer element type.

`add(a, b)` builds `arith.addf` or `arith.addi`, depending on the type, and
so on. The NumPy functions at the end are for the interpreter and for
constant folding.
"""

import numpy as np
from xdsl.dialects import arith
from xdsl.dialects.builtin import (
    AnyFloat,
    DenseIntOrFPElementsAttr,
    Float16Type,
    Float32Type,
    Float64Type,
    FloatAttr,
    IntegerAttr,
    IntegerType,
)
from xdsl.ir import Attribute, Operation, OpResult, SSAValue


def is_float(element_type: Attribute) -> bool:
    return isinstance(element_type, AnyFloat)


def is_integer(element_type: Attribute) -> bool:
    return isinstance(element_type, IntegerType)


def is_numeric(element_type: Attribute) -> bool:
    """The element types `algeco` works on: floats and integers."""
    return is_float(element_type) or is_integer(element_type)


# ---------------------------------------------------------------------------
# IR: scalar operations of the element type of their operands
# ---------------------------------------------------------------------------


def add(lhs: SSAValue, rhs: SSAValue) -> Operation:
    """lhs + rhs: `arith.addf` or `arith.addi`."""
    return arith.AddfOp(lhs, rhs) if is_float(lhs.type) else arith.AddiOp(lhs, rhs)


def mul(lhs: SSAValue, rhs: SSAValue) -> Operation:
    """lhs * rhs: `arith.mulf` or `arith.muli`."""
    return arith.MulfOp(lhs, rhs) if is_float(lhs.type) else arith.MuliOp(lhs, rhs)


def maximum(lhs: SSAValue, rhs: SSAValue) -> Operation:
    """max(lhs, rhs): `arith.maximumf` or `arith.maxsi` (signed)."""
    if is_float(lhs.type):
        return arith.MaximumfOp(lhs, rhs)
    return arith.MaxSIOp(lhs, rhs)


def zero(element_type: Attribute) -> Operation:
    """`arith.constant 0` of the element type (0.0 for floats)."""
    if is_float(element_type):
        return arith.ConstantOp(FloatAttr(0.0, element_type))
    assert isinstance(element_type, IntegerType)
    return arith.ConstantOp(IntegerAttr(0, element_type))


def is_add(op: object) -> bool:
    """Is `op` an addition, `arith.addf` or `arith.addi`?"""
    return isinstance(op, arith.AddfOp | arith.AddiOp)


def is_zero(value: SSAValue) -> bool:
    """Is `value` an `arith.constant` zero (+0.0 for floats)?"""
    if not (isinstance(value, OpResult) and isinstance(value.op, arith.ConstantOp)):
        return False
    attr = value.op.value
    if isinstance(attr, FloatAttr):
        return attr.value.data == 0.0 and not np.signbit(attr.value.data)
    return isinstance(attr, IntegerAttr) and attr.value.data == 0


# ---------------------------------------------------------------------------
# NumPy: the same operations on arrays
# ---------------------------------------------------------------------------

_FLOAT_DTYPES = {
    Float16Type: np.float16,
    Float32Type: np.float32,
    Float64Type: np.float64,
}


def numpy_dtype(element_type: Attribute) -> np.dtype:
    """The NumPy dtype of an element type (signless integers as signed)."""
    for type_, dtype in _FLOAT_DTYPES.items():
        if isinstance(element_type, type_):
            return np.dtype(dtype)
    if isinstance(element_type, IntegerType) and element_type.width.data in (
        8,
        16,
        32,
        64,
    ):
        return np.dtype(f"int{element_type.width.data}")
    raise NotImplementedError(f"no NumPy dtype for {element_type}")


def maximumf(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """`arith.maximumf` in NumPy: NaN wins, and max(-0.0, +0.0) = +0.0.

    Unlike `np.maximum`, which returns its first operand for two zeros.
    """
    a, b = np.asarray(a), np.asarray(b)
    result = np.maximum(a, b)
    both_zero = (a == 0) & (b == 0)
    negative = np.signbit(a) & np.signbit(b)
    zeros = np.where(negative, -0.0, 0.0)
    return np.where(both_zero, zeros, result).astype(result.dtype)


def maximum_of_arrays(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """`maximum` on NumPy arrays: `maximumf` for floats, `np.maximum` for integers."""
    if np.issubdtype(np.result_type(a, b), np.floating):
        return maximumf(a, b)
    return np.maximum(a, b)


def constant_value(value: SSAValue) -> np.ndarray | None:
    """The contents of `value` as an array if it is an `arith.constant` tensor,
    or None."""
    if not (isinstance(value, OpResult) and isinstance(value.op, arith.ConstantOp)):
        return None
    attr = value.op.value
    if not isinstance(attr, DenseIntOrFPElementsAttr):
        return None
    shape = attr.get_shape()
    data = np.asarray(attr.get_values(), dtype=numpy_dtype(attr.get_element_type()))
    return np.full(shape, data[0]) if data.size == 1 else data.reshape(shape)

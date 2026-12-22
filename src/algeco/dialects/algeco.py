"""The `algeco` dialect: the frontend's operations on tensors.

The named operations (`add`, `max`, `matmul`, `broadcast`) take tensors and
return new tensors. `algeco.generic` describes any of them as a loop nest, on
tensors or on buffers. All operations work on float and integer elements.
"""

from collections.abc import Sequence
from typing import ClassVar

from xdsl.dialect_interfaces.constant_materialization import (
    ConstantMaterializationInterface,
)
from xdsl.dialects import arith
from xdsl.dialects.builtin import (
    AffineMapAttr,
    ArrayAttr,
    DenseArrayBase,
    DenseIntOrFPElementsAttr,
    MemRefType,
    ShapedType,
    StringAttr,
    TensorType,
    i64,
)
from xdsl.interfaces import HasFolderInterface
from xdsl.ir import Attribute, Dialect, Region, SSAValue
from xdsl.ir.affine import AffineConstantExpr, AffineDimExpr, AffineMap  # noqa: F401
from xdsl.irdl import (
    IRDLOperation,
    ParsePropInAttrDict,
    VarConstraint,
    base,
    irdl_op_definition,
    operand_def,
    opt_result_def,
    prop_def,
    region_def,
    result_def,
    traits_def,
    var_operand_def,
)
from xdsl.pattern_rewriter import RewritePattern
from xdsl.traits import (
    EffectInstance,
    HasCanonicalizationPatternsTrait,
    HasParent,
    IsTerminator,
    MemoryEffect,
    MemoryEffectKind,
    Pure,
)
from xdsl.utils.exceptions import VerifyException

# constant_value and maximum_of_arrays are for MaxOp.fold_constants.
from algeco.scalar import constant_value, is_numeric, maximum_of_arrays  # noqa: F401


def check_element_types(op: IRDLOperation) -> None:
    """All operands and results have the same element type, a float or an integer."""
    types = {v.type.get_element_type() for v in (*op.operands, *op.results)}
    if len(types) != 1:
        raise VerifyException(f"'{op.name}': operands of different element types")
    if not is_numeric(types.pop()):
        raise VerifyException(f"'{op.name}' works on float and integer tensors")


class MaxCanonicalization(HasCanonicalizationPatternsTrait):
    @classmethod
    def get_canonicalization_patterns(cls) -> tuple[RewritePattern, ...]:
        from algeco.transforms.canonicalize_algeco import (
            HoistBroadcastOutOfMax,
            ReassociateMax,
        )

        return (ReassociateMax(), HoistBroadcastOutOfMax())


@irdl_op_definition
class AddOp(IRDLOperation):
    """Elementwise `lhs + rhs`, on two tensors of the same shape."""

    name = "algeco.add"

    T: ClassVar = VarConstraint("T", base(TensorType))
    lhs = operand_def(T)
    rhs = operand_def(T)
    result = result_def(T)

    traits = traits_def(Pure())
    assembly_format = "$lhs `,` $rhs attr-dict `:` type($result)"

    def __init__(self, lhs, rhs):
        super().__init__(operands=[lhs, rhs], result_types=[lhs.type])

    def verify_(self) -> None:
        check_element_types(self)


@irdl_op_definition
class MaxOp(IRDLOperation, HasFolderInterface):
    """Elementwise `max(lhs, rhs)` on tensors of the same shape (`arith.maximumf` on
    floats, `arith.maxsi` on integers)."""

    name = "algeco.max"

    T: ClassVar = VarConstraint("T", base(TensorType))
    lhs = operand_def(T)
    rhs = operand_def(T)
    result = result_def(T)

    traits = traits_def(Pure(), MaxCanonicalization())
    assembly_format = "$lhs `,` $rhs attr-dict `:` type($result)"

    def __init__(self, lhs, rhs):
        super().__init__(operands=[lhs, rhs], result_types=[lhs.type])

    def verify_(self) -> None:
        check_element_types(self)

    def fold(self) -> Sequence[SSAValue | Attribute] | None:
        """Return an existing value or a constant for the result, or None."""
        if self.lhs == self.rhs:  # max(a, a) = a, also for NaN and signed zeros
            return [self.lhs]
        return self.fold_constants()

    def fold_constants(self) -> Sequence[Attribute] | None:
        """max(c1, c2) -> c, computed at compile time, if both operands are constants.

        Returns a list with one `DenseIntOrFPElementsAttr` of the result type, or
        None if an operand is not a constant.
        """
        a, b = constant_value(self.lhs), constant_value(self.rhs)
        if a is None or b is None:
            return None
        result = maximum_of_arrays(a, b)
        return [
            DenseIntOrFPElementsAttr.from_list(
                self.result.type, result.ravel().tolist()
            )
        ]


@irdl_op_definition
class MatmulOp(IRDLOperation):
    """Matrix product (m, p) x (p, n) -> (m, n), starting from zero.

    Operands `lhs` and `rhs`, result `result`, no side effects. Syntax::

        %0 = algeco.matmul %a, %b
               : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>

    `MatmulOp(lhs, rhs)` computes the result type. The verifier checks that
    the operands and the result have the same element type, are 2-d tensors,
    that the inner dimensions match (the message contains "mismatch"), and
    that the result has shape (m, n).
    """

    name = "algeco.matmul"

    lhs = operand_def(TensorType)
    rhs = operand_def(TensorType)
    result = result_def(TensorType)

    traits = traits_def(Pure())
    assembly_format = (
        "$lhs `,` $rhs attr-dict `:` `(` type($lhs) `,` type($rhs) `)` `->` "
        "type($result)"
    )

    def __init__(self, lhs, rhs):
        (m, _), (_, n) = lhs.type.get_shape(), rhs.type.get_shape()
        result = TensorType(lhs.type.element_type, (m, n))
        super().__init__(operands=[lhs, rhs], result_types=[result])

    def verify_(self) -> None:
        check_element_types(self)
        shapes = [v.type.get_shape() for v in (self.lhs, self.rhs, self.result)]
        if any(len(s) != 2 for s in shapes):
            raise VerifyException("'algeco.matmul' works on 2-d tensors")
        (m, p), (p2, n), result = shapes
        if p != p2:
            raise VerifyException(
                f"'algeco.matmul': inner dimension mismatch ({p} and {p2})"
            )
        if result != (m, n):
            raise VerifyException(
                f"'algeco.matmul': result must be {m}x{n}, not "
                f"{'x'.join(map(str, result))}"
            )


@irdl_op_definition
class BroadcastOp(IRDLOperation):
    """Broadcast a tensor to a larger shape, following NumPy's rules.

    Operand `input`, result `result`, no side effects. Syntax::

        %1 = algeco.broadcast %b : tensor<256xf32> -> tensor<8x256xf32>

    `BroadcastOp(input, shape)` takes the target shape. The verifier checks
    the element types and that the input shape broadcasts to the result shape.
    """

    name = "algeco.broadcast"

    input = operand_def(TensorType)
    result = result_def(TensorType)

    traits = traits_def(Pure())
    assembly_format = "$input attr-dict `:` type($input) `->` type($result)"

    def __init__(self, input, shape):
        result = TensorType(input.type.element_type, shape)
        super().__init__(operands=[input], result_types=[result])

    def verify_(self) -> None:
        check_element_types(self)
        source = self.input.type.get_shape()
        target = self.result.type.get_shape()
        offset = len(target) - len(source)
        if offset < 0 or any(
            size not in (1, target[offset + d]) for d, size in enumerate(source)
        ):
            raise VerifyException(
                f"'algeco.broadcast': cannot broadcast {source} to {target}"
            )


# ---------------------------------------------------------------------------
# Part 2: the generic operation
# ---------------------------------------------------------------------------

PARALLEL, REDUCTION = "parallel", "reduction"


class GenericMemoryEffect(MemoryEffect):
    """No side effects on tensors; on buffers, reads and writes memory."""

    @classmethod
    def get_effects(cls, op):
        assert isinstance(op, GenericOp)
        if isinstance(op.output.type, TensorType):
            return frozenset()
        return frozenset(
            {
                EffectInstance(MemoryEffectKind.READ),
                EffectInstance(MemoryEffectKind.WRITE),
            }
        )


@irdl_op_definition
class GenericOp(IRDLOperation):
    """A loop nest, described by indexing maps and a scalar body.

    The matrix product, on tensors::

        %r = algeco.generic ins(%x, %w : tensor<8x64xf32>, tensor<64x256xf32>)
               outs(%init : tensor<8x256xf32>)
               attributes {indexing_maps = [affine_map<(i, j, k) -> (i, k)>,
                                            affine_map<(i, j, k) -> (k, j)>,
                                            affine_map<(i, j, k) -> (i, j)>],
                           iterator_types = ["parallel", "parallel", "reduction"]} {
        ^bb0(%a: f32, %b: f32, %acc: f32):
          %p = arith.mulf %a, %b : f32
          %s = arith.addf %acc, %p : f32
          algeco.yield %s : f32
        } -> tensor<8x256xf32>

    - `iterator_types`: "parallel" or "reduction", one per loop.
    - `indexing_maps`: one per operand, inputs first, then the output. The map
      of an operand gives the element that an iteration reads or writes.
    - The body gets one element of every operand, the output's current value
      last, and yields the new value of the output element.

    The sizes of the loops come from the operands. A reduction adds up its
    terms in the order of its dimensions. On tensors the op returns a new
    tensor of the output's type; on memrefs it writes into the output and has
    no result.
    """

    name = "algeco.generic"

    inputs = var_operand_def(base(TensorType) | base(MemRefType))
    output = operand_def(base(TensorType) | base(MemRefType))
    result = opt_result_def(TensorType)

    indexing_maps = prop_def(ArrayAttr[AffineMapAttr])
    iterator_types = prop_def(ArrayAttr[StringAttr])

    body = region_def("single_block")

    traits = traits_def(GenericMemoryEffect())
    irdl_options = (ParsePropInAttrDict(),)
    assembly_format = (
        "(`ins` `(` $inputs^ `:` type($inputs) `)`)? "
        "`outs` `(` $output `:` type($output) `)` "
        "attr-dict-with-keyword $body (`->` type($result)^)?"
    )

    def __init__(
        self,
        inputs: Sequence[SSAValue],
        output: SSAValue,
        indexing_maps: Sequence[AffineMap],
        iterator_types: Sequence[str],
        body: Region,
    ):
        result_types = [output.type] if isinstance(output.type, TensorType) else []
        super().__init__(
            operands=[inputs, output],
            result_types=[result_types],
            properties={
                "indexing_maps": ArrayAttr([AffineMapAttr(m) for m in indexing_maps]),
                "iterator_types": ArrayAttr([StringAttr(t) for t in iterator_types]),
            },
            regions=[body],
        )

    def verify_(self) -> None:
        """Check what the field definitions cannot express."""
        self.verify_operands()
        self.verify_maps()
        self.verify_body()

    def verify_operands(self) -> None:
        """Check the operand kinds, the result and the iterator types."""
        operands = [*self.inputs, self.output]
        on_tensors = isinstance(self.output.type, TensorType)
        kind = TensorType if on_tensors else MemRefType
        if not all(isinstance(v.type, kind) for v in operands):
            raise VerifyException(
                "'algeco.generic': operands must be all tensors or all memrefs"
            )
        if on_tensors != (self.result is not None):
            raise VerifyException(
                "'algeco.generic' has a result on tensors and none on memrefs"
            )
        if self.result is not None and self.result.type != self.output.type:
            raise VerifyException(
                "'algeco.generic': the result must have the type of the output"
            )
        for t in self.iterators():
            if t not in (PARALLEL, REDUCTION):
                raise VerifyException(f"'algeco.generic': unknown iterator type '{t}'")

    def verify_maps(self) -> None:
        """Check the indexing maps. Raise a `VerifyException` if one rule fails:

        - one map per operand
        - each map has one dimension per iterator, no symbols, and one result
          per dimension of its operand
        - map results are dimensions or in-bounds constants
        - every dimension appears alone as a result of some map, and all
          operands agree on its size
        - the output map has every parallel dimension exactly once, and
          nothing else
        """
        operands = [*self.inputs, self.output]
        maps = self.maps()
        iterators = self.iterators()
        if len(maps) != len(operands):
            raise VerifyException(
                f"'algeco.generic': expected {len(operands)} indexing maps "
                f"(one per operand), got {len(maps)}"
            )
        for n, (value, m) in enumerate(zip(operands, maps, strict=True)):
            if m.num_dims != len(iterators) or m.num_symbols != 0:
                raise VerifyException(
                    f"'algeco.generic': indexing map #{n} must have "
                    f"{len(iterators)} dimensions (one per iterator) and no symbols"
                )
            shape = value.type.get_shape()
            if len(m.results) != len(shape):
                raise VerifyException(
                    f"'algeco.generic': indexing map #{n} has {len(m.results)} "
                    f"results, but its operand has rank {len(shape)}"
                )
            for expr, size in zip(m.results, shape, strict=True):
                if isinstance(expr, AffineConstantExpr):
                    if not 0 <= expr.value < size:
                        raise VerifyException(
                            f"'algeco.generic': constant {expr.value} in indexing "
                            f"map #{n} is out of bounds"
                        )
                elif not isinstance(expr, AffineDimExpr):
                    raise VerifyException(
                        f"'algeco.generic': results of indexing map #{n} must be "
                        f"a dimension or a constant, not '{expr}'"
                    )

        sizes: dict[int, int] = {}
        for value, m in zip(operands, maps, strict=True):
            for expr, size in zip(m.results, value.type.get_shape(), strict=True):
                if isinstance(expr, AffineDimExpr):
                    if sizes.setdefault(expr.position, size) != size:
                        raise VerifyException(
                            f"'algeco.generic': operands disagree on the size of "
                            f"d{expr.position} ({sizes[expr.position]} and {size})"
                        )
        for d in range(len(iterators)):
            if d not in sizes:
                raise VerifyException(
                    f"'algeco.generic': no operand gives the size of d{d}"
                )

        out_dims = [
            e.position if isinstance(e, AffineDimExpr) else None
            for e in maps[-1].results
        ]
        parallel = [d for d, t in enumerate(iterators) if t == PARALLEL]
        if sorted(d for d in out_dims if d is not None) != parallel or None in out_dims:
            raise VerifyException(
                "'algeco.generic': the output map must use every parallel "
                "dimension exactly once, and nothing else"
            )

    def verify_body(self) -> None:
        """Check the block arguments, the terminator, and values from above."""
        block = self.body.block
        elements = [v.type.get_element_type() for v in [*self.inputs, self.output]]
        if [a.type for a in block.args] != elements:
            raise VerifyException(
                "'algeco.generic': the body needs one block argument per operand, "
                "with its element type"
            )
        last = block.last_op
        if not isinstance(last, YieldOp) or last.value.type != elements[-1]:
            raise VerifyException(
                "'algeco.generic': the body must end with an algeco.yield of the "
                "output's element type"
            )

        # Only scalars may come from above.
        for op in block.walk():
            for value in op.operands:
                if isinstance(value.type, ShapedType) and not self.is_ancestor(
                    value.owner
                ):
                    raise VerifyException(
                        "'algeco.generic': the body may only use scalars from above"
                    )

    def maps(self) -> list[AffineMap]:
        """The indexing maps, inputs first, then the output."""
        return [m.data for m in self.indexing_maps]

    def iterators(self) -> list[str]:
        """The iterator types, "parallel" or "reduction", one per dimension."""
        return [t.data for t in self.iterator_types]

    def loop_sizes(self) -> tuple[int, ...]:
        """The size of every dimension of the iteration space."""
        sizes: dict[int, int] = {}
        for value, m in zip([*self.inputs, self.output], self.maps(), strict=True):
            assert isinstance(value.type, ShapedType)
            for expr, size in zip(m.results, value.type.get_shape(), strict=True):
                if isinstance(expr, AffineDimExpr):
                    sizes.setdefault(expr.position, size)
        return tuple(sizes[d] for d in range(len(self.iterator_types)))


@irdl_op_definition
class YieldOp(IRDLOperation):
    """Terminates a generic's body with the new value of the output element."""

    name = "algeco.yield"

    value = operand_def()

    traits = traits_def(IsTerminator(), HasParent(GenericOp), Pure())
    assembly_format = "$value attr-dict `:` type($value)"

    def __init__(self, value: SSAValue):
        super().__init__(operands=[value])


# ---------------------------------------------------------------------------
# Task 3: the transpose
# ---------------------------------------------------------------------------


class TransposeCanonicalization(HasCanonicalizationPatternsTrait):
    @classmethod
    def get_canonicalization_patterns(cls) -> tuple[RewritePattern, ...]:
        from algeco.transforms.transposes import ComposeTransposes

        return (ComposeTransposes(),)


@irdl_op_definition
class TransposeOp(IRDLOperation, HasFolderInterface):
    """The dimensions of a tensor in another order, like `np.transpose`.

    Dimension `r` of the result is dimension `permutation[r]` of the input::

        %wt = algeco.transpose %w {permutation = array<i64: 1, 0>}
                : tensor<256x10xf32> -> tensor<10x256xf32>

    so `%wt[j, k] = %w[k, j]`. `TransposeOp(input, permutation)` computes the
    result type.

    The folder only removes a transpose that changes nothing (the identity
    permutation). Folding the transpose of a constant changes how the constant
    is stored, a decision: `algeco-fold-constants` does it, with
    `fold_constants`, after the layout pass.
    """

    name = "algeco.transpose"

    input = operand_def(TensorType)
    result = result_def(TensorType)
    permutation = prop_def(DenseArrayBase.constr(i64))

    traits = traits_def(Pure(), TransposeCanonicalization())
    irdl_options = (ParsePropInAttrDict(),)
    assembly_format = "$input attr-dict `:` type($input) `->` type($result)"

    def __init__(self, input: SSAValue, permutation: Sequence[int]):
        assert isinstance(input.type, TensorType)
        shape = input.type.get_shape()
        result = TensorType(input.type.element_type, [shape[p] for p in permutation])
        super().__init__(
            operands=[input],
            result_types=[result],
            properties={"permutation": DenseArrayBase.from_list(i64, permutation)},
        )

    def perm(self) -> tuple[int, ...]:
        """The permutation, as a tuple of ints."""
        return tuple(self.permutation.get_values())

    def verify_(self) -> None:
        check_element_types(self)
        source = self.input.type.get_shape()
        perm = self.perm()
        if sorted(perm) != list(range(len(source))):
            raise VerifyException(
                f"'algeco.transpose': {list(perm)} is not a permutation of the "
                f"{len(source)} dimensions of the input"
            )
        expected = tuple(source[p] for p in perm)
        if self.result.type.get_shape() != expected:
            raise VerifyException(
                f"'algeco.transpose': result must be {'x'.join(map(str, expected))}"
            )

    def fold(self) -> Sequence[SSAValue | Attribute] | None:
        """transpose(x) -> x, if the permutation is the identity."""
        if self.perm() == tuple(range(len(self.perm()))):
            return [self.input]
        return None

    def fold_constants(self) -> Sequence[Attribute] | None:
        """The transposed constant, if the input is a constant; None otherwise.

        Called by `algeco-fold-constants`, not by the folder (see above). Your
        code is `fold_transpose` in `transforms/transposes.py`.
        """
        from algeco.transforms.transposes import fold_transpose

        return fold_transpose(self)


class AlgecoConstants(ConstantMaterializationInterface):
    """Turns constants returned by folders into `arith.constant`."""

    def materialize_constant(self, value: Attribute, type: Attribute):
        if isinstance(value, DenseIntOrFPElementsAttr) and value.type == type:
            return arith.ConstantOp(value)
        return None


Algeco = Dialect(
    "algeco",
    [
        AddOp,
        MaxOp,
        MatmulOp,
        BroadcastOp,
        GenericOp,
        YieldOp,
        TransposeOp,
    ],
    [],
    [AlgecoConstants()],
)

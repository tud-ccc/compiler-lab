"""Task 2, part 3: `algeco-bufferize`, from tensors to buffers.

Gives every tensor value a buffer (`memref`). Generics write into their
`outs` buffer, in place where possible, and the function writes its result
into a new last argument `%out`. Run `algeco-generalize` first::

    algeco input.mlir -p algeco-generalize,algeco-bufferize
"""

from dataclasses import dataclass, field

from xdsl.context import Context
from xdsl.dialects import arith, func, memref, tensor
from xdsl.dialects.builtin import (
    MemRefType,
    ModuleOp,
    StringAttr,
    TensorType,
    UnitAttr,
)
from xdsl.ir import Operation, SSAValue
from xdsl.ir.affine import AffineMap  # noqa: F401
from xdsl.passes import ModulePass
from xdsl.rewriter import InsertPoint, Rewriter

from algeco.dialects.algeco import PARALLEL, GenericOp, YieldOp  # noqa: F401
from algeco.transforms.generalize import body  # noqa: F401


def memref_type(type: TensorType) -> MemRefType:
    """The buffer type of a tensor type: same shape, same element type."""
    return MemRefType(type.element_type, type.get_shape())


def can_write_in_place(op: GenericOp) -> bool:
    """Can `op` write its result into the buffer of its `outs` tensor?

    Only if the tensor has exactly one use, the `outs` of `op`, and is a
    `tensor.empty` or the result of another generic (not a function argument
    or a constant).
    """
    init = op.output
    return isinstance(init.owner, tensor.EmptyOp | GenericOp) and init.has_one_use()


def result_destination(returned: SSAValue) -> SSAValue | None:
    """The `tensor.empty` that the returned value is built in, or None.

    Follow the `outs` operands back from `returned`, as long as the generics
    write in place. If the chain ends in a `tensor.empty`, its buffer will be
    `%out`.
    """
    value = returned
    while isinstance(value.owner, GenericOp) and can_write_in_place(value.owner):
        value = value.owner.output
    return value if isinstance(value.owner, tensor.EmptyOp) else None


@dataclass
class Bufferizer:
    """Bufferizes one function.

    New operations go before the tensor operation they replace. The driver
    erases the tensor operations at the end.
    """

    function: func.FuncOp
    module: ModuleOp
    # The buffer that holds each tensor value.
    buffers: dict[SSAValue, SSAValue] = field(default_factory=dict)
    # Our allocations, to free at the end.
    allocs: list[SSAValue] = field(default_factory=list)

    def allocate(self, type: TensorType, before: Operation) -> SSAValue:
        """A new buffer (`memref.alloc`) for a tensor of `type`.

        It is inserted before `before` and remembered in `self.allocs`.
        """
        alloc = memref.AllocOp.get(type.element_type, shape=type.get_shape())
        Rewriter.insert_op(alloc, InsertPoint.before(before))
        alloc.memref.name_hint = f"t{len(self.allocs)}"
        self.allocs.append(alloc.memref)
        return alloc.memref

    def copy(self, source: SSAValue, dest: SSAValue, before: Operation) -> None:
        """Copy the buffer `source` into `dest` (same type), before `before`.

        The copy is an all-parallel `algeco.generic` on buffers with identity maps,
        whose body yields the element of `source`.
        """
        rank = len(dest.type.get_shape())
        generic = GenericOp(
            inputs=[source],
            output=dest,
            indexing_maps=[AffineMap.identity(rank)] * 2,
            iterator_types=[PARALLEL] * rank,
            body=body(dest.type.element_type, 2, lambda emit, args: args[0]),
        )
        Rewriter.insert_op(generic, InsertPoint.before(before))

    def bufferize_generic(self, op: GenericOp) -> None:
        """Insert the same generic on buffers before `op`.

        It keeps the maps, iterator types and body of `op`, and reads the buffers
        of the inputs. It writes into the buffer of `outs` if
        `can_write_in_place(op)`, otherwise into a new buffer holding a copy of
        `outs`. Records that buffer for the result in `self.buffers`.
        """
        if can_write_in_place(op):
            dest = self.buffers[op.output]
        else:
            dest = self.allocate(op.output.type, op)
            self.copy(self.buffers[op.output], dest, op)
        generic = GenericOp(
            inputs=[self.buffers[value] for value in op.inputs],
            output=dest,
            indexing_maps=op.maps(),
            iterator_types=op.iterators(),
            body=op.detach_region(op.body),
        )
        Rewriter.insert_op(generic, InsertPoint.before(op))
        self.buffers[op.result] = dest

    def bufferize_return(self, op: func.ReturnOp, out: SSAValue) -> None:
        """Finish the function, before the return `op`.

        Copies the returned value into `out`, unless it is already there, and
        frees every allocation (in any order). The driver then replaces `op` with
        an empty `func.return`.
        """
        result = self.buffers[op.arguments[0]]
        if result is not out:
            self.copy(result, out, op)
        for buffer in reversed(self.allocs):
            Rewriter.insert_op(memref.DeallocOp.get(buffer), InsertPoint.before(op))

    def run(self) -> None:
        block = self.function.body.block
        tensor_args = list(block.args)
        tensor_ops = list(block.ops)
        return_op = block.last_op
        assert isinstance(return_op, func.ReturnOp) and len(return_op.arguments) == 1
        returned = return_op.arguments[0]

        for arg in tensor_args:
            buffer = block.insert_arg(memref_type(arg.type), len(block.args))
            buffer.name_hint = arg.name_hint
            self.buffers[arg] = buffer
        out = block.insert_arg(memref_type(returned.type), len(block.args))
        out.name_hint = "out"

        destination = result_destination(returned)
        if destination is not None:
            self.buffers[destination] = out

        for op in tensor_ops:
            if isinstance(op, GenericOp):
                self.bufferize_generic(op)
            elif isinstance(op, tensor.EmptyOp):
                if op.tensor not in self.buffers:  # not the destination of the result
                    self.buffers[op.tensor] = self.allocate(op.tensor.type, op)
            elif isinstance(op, arith.ConstantOp) and isinstance(
                op.result.type, TensorType
            ):
                self.buffers[op.result] = self.global_constant(op)
            elif isinstance(op, func.ReturnOp):
                self.bufferize_return(op, out)
                Rewriter.insert_op(func.ReturnOp(), InsertPoint.before(op))
            elif any(
                isinstance(v.type, TensorType) for v in (*op.operands, *op.results)
            ):
                raise ValueError(
                    f"algeco-bufferize: cannot bufferize '{op.name}' "
                    "(run algeco-generalize first)"
                )
            else:
                continue  # a scalar operation: nothing to do
            # Detached now, erased below: its operands are still tensor values.
            op.detach()

        # Erase the tensor operations, users before definitions.
        for op in reversed(tensor_ops):
            if op.parent is None:
                op.erase()
        for arg in tensor_args:
            block.erase_arg(arg)
        self.function.update_function_type()

    def global_constant(self, op: arith.ConstantOp) -> SSAValue:
        """A read-only global with the data of `op`, read before `op`."""
        type = memref_type(op.result.type)
        symbols = {
            g.sym_name.data
            for g in self.module.ops
            if isinstance(g, memref.GlobalOp | func.FuncOp)
        }
        # Prefixed, so that a constant called e.g. `malloc` or `free` cannot
        # clash with the C library functions the lowered code calls.
        base = symbol = f"cst_{op.result.name_hint or 'cst'}"
        n = 0
        while symbol in symbols:
            n += 1
            symbol = f"{base}_{n}"
        global_op = memref.GlobalOp.get(
            StringAttr(symbol), type, op.value, constant=UnitAttr(), alignment=64
        )
        Rewriter.insert_op(global_op, InsertPoint.before(self.function))
        get = memref.GetGlobalOp(symbol, type)
        get.memref.name_hint = op.result.name_hint or symbol
        Rewriter.insert_op(get, InsertPoint.before(op))
        return get.memref


@dataclass(frozen=True)
class BufferizePass(ModulePass):
    """Give every tensor value of every function a buffer."""

    name = "algeco-bufferize"

    def apply(self, ctx: Context, op: ModuleOp) -> None:
        for function in list(op.ops):
            if isinstance(function, func.FuncOp):
                Bufferizer(function, op).run()

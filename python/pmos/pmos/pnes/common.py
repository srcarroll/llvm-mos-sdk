from dataclasses import dataclass, field, fields
from typing import dataclass_transform, get_args, Literal, Sequence, TypeAlias

from mlir import ir
from mlir.dialects import arith, scf, llvm

import numpy as np

__all__ = [
    "IfOp",
    "InfiniteLoopOp",
    "BasicStructClass",
    "create_index",
    "create_int",
    "global_array",
    "compi",
    "add",
    "div",
    "mult",
    "sub",
]


class _Block:
    def __init__(self, block: ir.Block):
        self.block = block
        self.ip = ir.InsertionPoint(block)

    def __enter__(self):
        self.ip.__enter__()
        return self.block

    def __exit__(self, exc_type, exc_value, traceback):
        scf.yield_([])
        return self.ip.__exit__(exc_type, exc_value, traceback)


class IfOp:
    """Class for creating an `scf.if` op.

    The condition for the if is set during instantiation of the class.
    This can be set with a literal integer or a `Value` of `bool` type.

    The blocks have their own context manager intended for generating code
    inside of them.

    TODO: This op currently does not return any values so this can only
    be used for operations that don't create SSA values.  Support returns.

    Fields:
        `then_block` (`_Block`): The block when the condition is true.
        `else_block` (`_Block`): The block when the condition is false.

    Example:
        if_op = IfOp(cond)
        with if_op.then_block:
            // some ops
        with if_op.else_block:
            // some other ops
    """

    def __init__(self, cond: ir.Value):
        self.if_op = scf.IfOp(cond, has_else=True)
        self.then_block = _Block(self.if_op.then_block)
        self.else_block = _Block(self.if_op.else_block)


class InfiniteLoopOp:
    """Create an infinite loop in which to insert operations.

    Infinite loop here is a `scf.while` (do-while) loop with an always true condition.
    Users can insert operations in the "do" branch of the loop.  An iteration
    count SSA value is created and can be accessed from the block argument
    of the "do" block.

    A context manager is implemented to set the insertion point to the start of
    the "do" block when entering the context.  That way, any operation that
    is invoked in the scope of the context will be inserted in the body of
    the "do" branch. Upon exiting the context, the iteration variable is incremented
    by 1, terminated with an `scf.yield`, and insertion point exited setting it
    to after the `scf.while` operation.

    """

    def __init__(self):
        init = arith.constant(ir.IndexType.get(), 0)
        true_val = arith.constant(ir.IntegerType.get_signless(1), True)
        self.while_op = scf.WhileOp([ir.IndexType.get()], [init])
        self.while_op.before.blocks.append()
        iteration = self.while_op.before.blocks[0].add_argument(
            ir.IndexType.get(), ir.Location.unknown()
        )
        with ir.InsertionPoint(self.while_op.before.blocks[0]):
            scf.condition(true_val, [iteration])
        self.while_op.after.blocks.append()
        iteration = self.while_op.after.blocks[0].add_argument(
            ir.IndexType.get(), ir.Location.unknown()
        )
        self.while_op.iteration = iteration

    def __enter__(self):
        self.ip = ir.InsertionPoint(self.while_op.after.blocks[0])
        self.ip.__enter__()
        return self.while_op

    def __exit__(self, exc_type, exc_value, traceback):
        one = arith.constant(ir.IndexType.get(), 1)
        next_val = arith.addi(self.while_op.iteration, one)
        scf.yield_([next_val])
        return self.ip.__exit__(exc_type, exc_value, traceback)


@dataclass(init=False)
@dataclass_transform(field_specifiers=(field,))
class BasicStructClass:
    """Base class for generating IR for `StructType` structures.

    This base class contains the required field `name` and all child
    clases must specify the actual desired struct fields.
    All fields of the struct must be scalar `int` or `float` (NYI).

    Child classes must be insantiated in the global scope.
    The class constructor automatically generates IR for defining
    the struct as an `llvm.global` op and populating the initializer region.

    A getter and setter are automatically generated for every field
    member specified in the child class.

    The getter emits IR for extracting the element's value from the struct:
        ptr = addressof @name
        element_ptr = getelementptr ptr, position
        return load element_ptr element_ptr

    The setter emits IR for inserting a value into an element of the struct:
        ptr = addressof @name
        element_ptr = getelementptr ptr, position
        store element_ptr value, element_ptr

    Example:
        ```python
            class ExampleStruct(pnes.StructClass):
                x: int
                y: int

            example = ExampleStruct(1, 3, "some_example")

            // get the SSA value for x
            x = example.x

            // set y with some SSA value
            example.y = arith.constant(ir.IntegerType.get_signless(8), 1)
        ```
    """

    name: str = field(kw_only=True)

    _pos_fields: dict[str, int] = field(default_factory=dict, init=False, repr=False)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        dataclass(cls, init=False)
        pos_names = [f.name for f in fields(cls) if f.init and not f.kw_only]
        cls._pos_fields = {name: idx for idx, name in enumerate(pos_names)}

    def __init__(self, *args, name):
        self.name = name
        i8 = ir.IntegerType.get_signless(8)
        struct_type = llvm.StructType.get_identified(f"{self.__class__.__name__}")
        struct_type.set_body([i8, i8, i8, i8], packed=False)
        global_op = llvm.mlir_global(
            struct_type,
            name,
            ir.Attribute.parse("#llvm.linkage<internal>"),
            alignment=1,
        )
        init_block = global_op.regions[0].blocks.append()
        with ir.InsertionPoint(init_block):
            agg = llvm.mlir_undef(struct_type)
            for field_name, arg in zip(self._pos_fields, args):
                agg = llvm.insertvalue(
                    agg,
                    llvm.mlir_constant(ir.IntegerAttr.get(i8, arg)),
                    [self._pos_fields[field_name]],
                )
            llvm.return_(arg=agg)

    def _gep(self, pos: int):
        pointer = llvm.mlir_addressof(ir.Type.parse("!llvm.ptr"), self.name)
        return llvm.getelementptr(
            ir.Type.parse("!llvm.ptr"),
            pointer,
            [],
            [pos],
            ir.IntegerType.get_signless(8),
            llvm.GEPNoWrapFlags.inbounds | llvm.GEPNoWrapFlags.nuw,
        )

    def __getattr__(self, name):
        pos = self._pos_fields.get(name)
        if pos is not None:
            return llvm.load(
                ir.IntegerType.get_signless(8), self._gep(pos), alignment=1
            )
        else:
            return super().__getattribute__(name)

    def __setattr__(self, name, value):
        pos = self._pos_fields.get(name)
        if pos is not None:
            llvm.store(value, self._gep(pos), alignment=1)
        else:
            super().__setattr__(name, value)


def create_int(val: int, width: int) -> ir.Value:
    return arith.constant(ir.IntegerType.get_signless(width), val)


def create_index(index: int) -> ir.Value:
    return arith.ConstantOp.create_index(index)


def global_array(
    name: str, array: Sequence[int] | str, *, constant: bool | None = None
):
    """Create an global array of integers or characters (both 8-bit)

    Args:
        `name` (`str`): The symbol name of the global var.
        `array` (`Sequence[int] | str`): The init value of the global.
            Either an array of integers or a string.
        `constant` (`bool | None`): Whether the array is constant.

    """
    if len(array) == 0:
        value = None
    else:
        if isinstance(array[0], str):
            value = ir.StringAttr.get(array)
        elif isinstance(array[0], int):
            value = ir.DenseElementsAttr.get(np.array(array, dtype=np.int8))
        else:
            raise ValueError("expected `array` to consist of `str` or `int` elements")
    return llvm.mlir_global(
        ir.Type.parse(f"!llvm.array<{len(array)} x i8>"),
        name,
        linkage=ir.Attribute.parse("#llvm.linkage<internal>"),
        value=value,
        alignment=1,
        constant=constant,
    )


PredicateType: TypeAlias = Literal[
    "eq", "ne ", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge"
]


def compi(a: int | ir.Value, b: int | ir.Value, predicate: str) -> ir.Value:
    """Integer Comparison."""
    if predicate not in get_args(PredicateType):
        raise ValueError(f"`predicate` should be one of {get_args(PredicateType)}")
    predicateAttr = getattr(arith, f"CmpIPredicate").__dict__[predicate]
    return arith.cmpi(predicateAttr, a, b)


##===----------------------------------------------------------------------===##
## Arithmetic operations
##===----------------------------------------------------------------------===##


def add(a: int | ir.Value, b: int | ir.Value):
    """Add two numbers"""
    return arith.addi(a, b)


def div(a: int | ir.Value, b: int | ir.Value):
    """Divide two numbers"""
    return arith.divui(a, b)


def mult(a: int | ir.Value, b: int | ir.Value):
    """Multiply two numbers"""
    return arith.muli(a, b)


def sub(a: int | ir.Value, b: int | ir.Value):
    """Subtract two numbers"""
    return arith.subi(a, b)

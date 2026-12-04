from dataclasses import dataclass, field, fields
import inspect
from typing import dataclass_transform, get_args, Literal, Optional, Sequence, TypeAlias

from mlir import ir
from mlir.dialects import arith, scf, llvm

import numpy as np

from .._compile_defs import _get_type

__all__ = [
    "IfOp",
    "InfiniteLoopOp",
    "PArray",
    "PStruct",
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


def _get_current_module() -> ir.Operation:
    op = ir.InsertionPoint.current.block.owner
    while op.parent is not None:
        if isinstance(op.opview, ir.Module):
            return op
        op = op.parent
    return op


class PAggregate:

    aggregate: llvm.GlobalOp | ir.Value = field(init=False, repr=False)
    aggregate_type: ir.Type = field(init=False, repr=False)

    def __init__(self, aggregate_type: ir.Type):
        if not isinstance(aggregate_type, llvm.ArrayType | llvm.StructType):
            raise TypeError(
                "expected `aggregate_type` to either be `ArrayType` or `StructType`"
            )
        self.aggregate_type = aggregate_type

    @classmethod
    def from_ptr(cls, ptr: ir.Value, aggregate_type: ir.Type):
        if not isinstance(ptr.type, llvm.PointerType):
            raise TypeError("expected `ptr` value to have `llvm.ptr` type")
        instance = cls.__new__(cls)
        instance.aggregate = ptr
        instance.aggregate_type = aggregate_type
        return instance

    @staticmethod
    def create(
        aggregate_type: ir.Type,
        name: str,
        *,
        inits: Optional[
            Sequence[int] | Sequence[ir.Value] | Sequence["llvm.GlobalOp | PArray"]
        ] = None,
        is_global: bool = True,
    ) -> llvm.GlobalOp | ir.Value:

        with ir.InsertionPoint(_get_current_module().regions[0].blocks[0]):
            global_op = llvm.mlir_global(
                aggregate_type,
                name,
                ir.Attribute.parse("#llvm.linkage<internal>"),
                alignment=1,
            )
            if inits is None:
                return global_op

            if any(type(arg) != type(inits[0]) for arg in inits):
                raise TypeError("expected all inits to be same type")
            if isinstance(inits[0], int):
                element_type = ir.IntegerType.get_signless(8)
            elif isinstance(inits[0], ir.Value):
                element_type = inits[0].type
            elif isinstance(inits[0], llvm.GlobalOp):
                element_type = llvm.PointerType.get()
            else:
                raise TypeError(
                    f"expected all inits to be `int` `Value` or `llvm.GlobalOp` but got {type(inits[0])}"
                )
            if is_global:
                if isinstance(aggregate_type, llvm.ArrayType) and isinstance(
                    inits[0], int
                ):
                    const_data = np.array(inits, dtype=np.int8)
                    const_attr = ir.DenseElementsAttr.get(const_data)
                    global_op.value = const_attr
                    return global_op

                init_block = global_op.regions[0].blocks.append()
                with ir.InsertionPoint(init_block):
                    agg = llvm.mlir_undef(aggregate_type)
                    for idx, arg in enumerate(inits):
                        if isinstance(arg, llvm.GlobalOp):
                            value = llvm.mlir_addressof(
                                llvm.PointerType.get(), arg.sym_name.value
                            )
                        elif isinstance(arg, int):
                            element_type = (
                                aggregate_type.element_type
                                if isinstance(aggregate_type, llvm.ArrayType)
                                else aggregate_type.body[idx]
                            )
                            value = llvm.mlir_constant(
                                ir.IntegerAttr.get(element_type, arg)
                            )
                        else:
                            raise TypeError(
                                "`Value` type inits are invalid for global arrays"
                            )
                        agg = llvm.insertvalue(
                            agg,
                            value,
                            [idx],
                        )
                    llvm.return_(arg=agg)

        if not is_global:
            ptr_type = llvm.PointerType.get()
            pointer = llvm.mlir_addressof(ptr_type, global_op.sym_name.value)
            for idx, arg in enumerate(inits):
                if isinstance(arg, llvm.GlobalOp):
                    value = llvm.mlir_addressof(
                        llvm.PointerType.get(), arg.sym_name.value
                    )
                elif isinstance(arg, int):
                    value = llvm.mlir_constant(ir.IntegerAttr.get(element_type, arg))
                else:
                    value = arg

                element_pointer = llvm.getelementptr(
                    ptr_type,
                    pointer,
                    [],
                    [0, idx],
                    aggregate_type,
                    llvm.GEPNoWrapFlags.inbounds | llvm.GEPNoWrapFlags.nuw,
                )
                llvm.store(value, element_pointer, alignment=1)

        return global_op

    def _gep(self, pos: int | ir.Value):
        if isinstance(pos, int):
            dynamic_indices = []
            static_indices = [0, pos]
        elif isinstance(pos, ir.Value):
            dynamic_indices = [pos]
            static_indices = [0, -2147483648]
        return llvm.getelementptr(
            llvm.PointerType.get(),
            self.ptr(),
            dynamic_indices,
            static_indices,
            self.aggregate_type,
            llvm.GEPNoWrapFlags.inbounds | llvm.GEPNoWrapFlags.nuw,
        )

    def _load_element(self, pos: int | ir.Value):
        try:
            element_type = self.aggregate_type.body[pos]
        except:
            element_type = self.aggregate_type.element_type
        return llvm.load(element_type, self._gep(pos), alignment=1)

    def _store_element(self, value: ir.Value, pos: int | ir.Value):
        llvm.store(value, self._gep(pos), alignment=1)

    def ptr(self):
        if isinstance(self.aggregate, llvm.GlobalOp):
            ptr_type = llvm.PointerType.get()
            return llvm.mlir_addressof(ptr_type, self.aggregate.sym_name.value)
        else:
            return self.aggregate

    def value(self):
        pointer = self.ptr()
        return llvm.load(self.aggregate_type, pointer)


class PArray(PAggregate):
    """Base class for generating IR for `ArraType` globals and values.

    The class constructor automatically generates IR for defining
    the array as a `llvm.global` op and populating the initializer region.


    Fields:
        `array`: (`llvm.GlobalOp`): The underlying `array` as a `llvm.GlobalOp`
        `length`: (`int`): The length of the array.
        `element_type`: (`Type`): The element type

    Methods:
        `value`: Emits IR for getting the value SSA value of the array.

        `ptr`: Emits IR for getting the pointer SSA value of the array.

        `__get_item__`: Emits IR for extracting the element's value from the array.
            ptr = addressof @name
            element_ptr = getelementptr ptr, [0, index]
            return load element_ptr element_ptr

        `__set_item__`: Emits IR for inserting a value into an element of the array:
            ptr = addressof @name
            element_ptr = getelementptr ptr, [0, index]
            store element_ptr value, element_ptr

    Example:
        ```python
            example = pnes.ArrayClass((global_0, global_1), "some_example")

            // get the SSA value for x
            x = example[3]

            // set y with some SSA value
            example[0] = arith.constant(ir.IntegerType.get_signless(8), 1)
        ```
    """

    length: int
    element_type: ir.Type

    def __init__(
        self,
        length: int,
        element_type: ir.Type,
        name: str,
        *,
        inits: Optional[
            Sequence[int] | Sequence[ir.Value] | Sequence["llvm.GlobalOp | PArray"]
        ] = None,
    ):
        if inits is not None:
            if len(inits) != length:
                raise ValueError(
                    f"number of inits must be equal to `length: got {inits} and {length} respectively"
                )
            inits = [arg.aggregate if isinstance(arg, PArray) else arg for arg in inits]
        caller_frame = inspect.currentframe().f_back
        array_type = llvm.ArrayType.get(element_type, length)
        self.aggregate = PAggregate.create(
            array_type,
            name,
            inits=inits,
            is_global=caller_frame.f_locals is caller_frame.f_globals,
        )
        self.length = length
        self.element_type = element_type
        super().__init__(array_type)

    def __getitem__(self, index: int | ir.Value):
        return self._load_element(index)

    def __setitem__(self, index: int | ir.Value, value: ir.Value):
        self._store_element(value, index)

    @classmethod
    def from_ptr(cls, ptr: ir.Value, length: int, element_type: ir.Type):
        return super().from_ptr(ptr, llvm.ArrayType.get(element_type, length))


@dataclass(init=False)
@dataclass_transform(field_specifiers=(field,))
class PStruct(PAggregate):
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

    struct: llvm.GlobalOp = field(init=False, repr=False)
    element_types: Sequence[ir.Type] = field(init=False, repr=False)
    _pos_fields: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _type_fields: dict[str, ir.Type] = field(
        default_factory=dict, init=False, repr=False
    )

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        dataclass(cls, init=False)
        pos_names = [f.name for f in fields(cls) if f.init and not f.kw_only]
        cls._pos_fields = {name: idx for idx, name in enumerate(pos_names)}
        cls._type_fields = {
            f.name: _get_type(f.type) for f in fields(cls) if f.init and not f.kw_only
        }

    def __init__(self, *args, name):
        struct_type = llvm.StructType.get_identified(f"{self.__class__.__name__}")
        struct_type.set_body(list(self._type_fields.values()), packed=False)
        caller_frame = inspect.currentframe().f_back
        self.aggregate = PAggregate.create(
            struct_type,
            name,
            inits=args,
            is_global=caller_frame.f_locals is caller_frame.f_globals,
        )
        super().__init__(struct_type)

    def __getattr__(self, name):
        pos = self._pos_fields.get(name)
        if pos is not None:
            return self._load_element(pos)
        else:
            return super().__getattribute__(name)

    def __setattr__(self, name, value):
        pos = self._pos_fields.get(name)
        if pos is not None:
            self._store_element(value, pos)
        else:
            super().__setattr__(name, value)

    @classmethod
    def from_ptr(cls, ptr: ir.Value):
        struct_type = llvm.StructType.get_identified(f"{cls.__name__}")
        struct_type.set_body(list(cls._type_fields.values()), packed=False)
        return super().from_ptr(ptr, struct_type)


def create_int(val: int, width: int = 8) -> ir.Value:
    return arith.constant(ir.IntegerType.get_signless(width), val)


def create_index(index: int) -> ir.Value:
    return arith.ConstantOp.create_index(index).result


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
        llvm.ArrayType.get(ir.IntegerType.get_signless(8), len(array)),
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

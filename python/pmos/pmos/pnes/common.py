from mlir import ir
from mlir.dialects import arith, scf

__all__ = [
    "IfOp",
    "InfiniteLoopOp",
    "create_index",
    "create_int",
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


def create_int(val: int, width: int = 8) -> ir.Value:
    return arith.constant(ir.IntegerType.get_signless(width), val)


def create_index(index: int) -> ir.Value:
    return arith.ConstantOp.create_index(index).result

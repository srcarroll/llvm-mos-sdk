from functools import partialmethod
from mlir.dialects import arith
from mlir.extras.dialects.arith import _binary_op, ScalarValue, constant


__all__ = [
    "UnsignedValue",
]

def _shift_op(self, other, *, op_fn, reverse=False):
    if isinstance(other, int):
        other = constant(other, type=self.type)
    lhs, rhs = (other, self) if reverse else (self, other)
    return op_fn(lhs, rhs)

class UnsignedValue(ScalarValue):
    """Thin wrapper around ScalarValue for emitting unsigned arithmetic ops.
    
    Only operations that depend on signedness are implemented here.
    Sign-agnostic ops are kept as is from `ScalarValue`.
    
    """
    # Unsigned comparisons
    __lt__ = partialmethod(_binary_op, op="cmp", predicate="lt", signedness="u")
    __le__ = partialmethod(_binary_op, op="cmp", predicate="le", signedness="u")
    __gt__ = partialmethod(_binary_op, op="cmp", predicate="gt", signedness="u")
    __ge__ = partialmethod(_binary_op, op="cmp", predicate="ge", signedness="u")

    # Unsigned division & modulo
    __floordiv__  = partialmethod(_binary_op, op="floordiv", signedness="u")
    __rfloordiv__ = partialmethod(_binary_op, op="floordiv", signedness="u", reverse=True)
    __mod__       = partialmethod(_binary_op, op="mod", signedness="u")
    __rmod__      = partialmethod(_binary_op, op="mod", signedness="u", reverse=True)

    # Bit Shifts
    __lshift__  = partialmethod(_shift_op, op_fn=arith.shli)
    __rlshift__ = partialmethod(_shift_op, op_fn=arith.shli, reverse=True)
    __rshift__  = partialmethod(_shift_op, op_fn=arith.shrui)
    __rrshift__ = partialmethod(_shift_op, op_fn=arith.shrui, reverse=True)

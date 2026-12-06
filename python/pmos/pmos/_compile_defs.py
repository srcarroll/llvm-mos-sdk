import functools
import inspect
from collections.abc import Callable
import inspect
from typing import Annotated, TypeAlias

from mlir.dialects import func
from mlir.extras.ast.canonicalize import canonicalize
from mlir.extras.dialects import arith, func, scf
from mlir import ir

from .structures import _get_type, PAggregate

__all__ = ["i8", "i16", "ptr", "PMOSFunc"]

i8: TypeAlias = Annotated[ir.IntegerType, "i8"]
i16: TypeAlias = Annotated[ir.IntegerType, "i16"]

ptr: TypeAlias = Annotated[ir.IntegerType, "!llvm.ptr"]


def _convert_ret(ret):
    items = (
        ret if isinstance(ret, (tuple, list)) else ([ret] if ret is not None else [])
    )
    converted = []

    for item in items:
        if isinstance(item, PAggregate):
            converted.append(item.value())
        else:
            converted.append(item)
    if not converted:
        return None
    return converted[0] if len(converted) == 1 else converted


class PMOSFunc:
    def __init__(self, function: Callable):
        sig = inspect.signature(function)
        positional_kinds = (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
        input_types = []
        for _, param in sig.parameters.items():
            if param.kind in positional_kinds:
                if param.annotation is inspect.Parameter.empty:
                    raise TypeError("expected all positional arguments to be annotated")
                input_types.append(_get_type(param.annotation))

        self.name = function.__name__
        canon_fn = canonicalize(using=(arith.canonicalizer, scf.canonicalizer))(
            function
        )

        self.py_ret_types = []

        @functools.wraps(canon_fn)
        def wrapped(*args, **kwargs):
            ret_vals = canon_fn(*args, **kwargs)
            if ret_vals is not None:
                if not isinstance(ret_vals, (tuple, list, ir.OpResultList)):
                    self.py_ret_types = [type(ret_vals)]
                else:
                    self.py_ret_types = [type(ret_val) for ret_val in ret_vals]

            return _convert_ret(ret_vals)

        func_attrs = {
            "llvm.passthrough": ir.ArrayAttr.get([ir.StringAttr.get("nounwind")])
        }
        self.func = func.func(emit=True, func_attrs=func_attrs)(wrapped)

    def __call__(self, *args, **kwargs):
        ret_vals = self.func(*args, **kwargs)

        if (
            isinstance(ret_vals, ir.Operation)
            and isinstance(ret_vals.opview, func.CallOp)
            and len(ret_vals.results) == 0
        ):
            if len(self.py_ret_types) != 0:
                raise RuntimeError(
                    "expect `len(self.py_ret_types) == 0` when `ret_vals` is `CallOp`"
                )
            ret_vals = []

        elif isinstance(ret_vals, ir.OpResult):
            if len(self.py_ret_types) != 1:
                raise RuntimeError(
                    "expect `len(self.py_ret_types) == 1` when `ret_vals` is `OpResult`"
                )
            ret_vals = [ret_vals]
        elif len(ret_vals) != len(self.py_ret_types):
            raise RuntimeError(
                "expect same number of `ret_vals` as `self.py_ret_types`"
            )

        new_ret_vals = []
        for ret_val, cls in zip(ret_vals, self.py_ret_types):
            if issubclass(cls, PAggregate):
                new_ret_vals.append(cls.from_value(ret_val))
            else:
                new_ret_vals.append(ret_val)
        if len(new_ret_vals) == 0:
            return None
        elif len(new_ret_vals) == 1:
            return new_ret_vals[0]

        return new_ret_vals

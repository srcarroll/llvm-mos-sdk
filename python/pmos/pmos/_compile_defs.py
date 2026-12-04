from collections.abc import Callable
import inspect
from typing import Annotated, TypeAlias, get_args, get_origin

from mlir.dialects import func
from mlir.extras.ast.canonicalize import canonicalize
from mlir.extras.dialects import arith, scf
from mlir import ir

__all__ = ["i8", "i16", "ptr", "PMOSFunc"]

i8: TypeAlias = Annotated[ir.IntegerType, "i8"]
i16: TypeAlias = Annotated[ir.IntegerType, "i16"]

ptr: TypeAlias = Annotated[ir.IntegerType, "!llvm.ptr"]


def _get_type(annotated):
    if isinstance(annotated, ir.Type):
        ty = annotated
    elif get_origin(annotated) is Annotated:
        annotation_args = get_args(annotated)
        if len(annotation_args) != 2 or not issubclass(annotation_args[0], ir.Type):
            raise TypeError(
                "expected all positional arguments to be annotated with a subclass of `Type`"
            )
        ty = ir.Type.parse(annotation_args[1])
    else:
        raise TypeError(
            "expected all positional arguments to be annotated with a subclass of `Type`"
        )
    return ty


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
        self.func = func.FuncOp.from_py_func(*input_types)(
            canonicalize(using=(arith.canonicalizer, scf.canonicalizer))(function)
        )
        self.func.func_op.attributes["llvm.passthrough"] = ir.ArrayAttr.get(
            [ir.StringAttr.get("nounwind")]
        )

    def __call__(self, *args, **kwargs):
        return self.func(*args, **kwargs)

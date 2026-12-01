from collections.abc import Callable

from mlir.dialects import func

__all__ = ["PMOSFunc"]


class PMOSFunc:
    def __init__(self, function: Callable):
        self.name = function.__name__
        self.func = func.FuncOp.from_py_func()(function)

    def __call__(self, *args, **kwargs):
        return self.func(*args, **kwargs)

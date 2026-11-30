from typing import Literal, TypeAlias, get_args

from mlir import ir
from mlir.dialects import anes

from .._helpers import (
    _check_or_get_i8_value,
)

__all__ = [
    "read",
    "check_button",
]


ButtonType: TypeAlias = Literal[
    "up", "down", "left", "right", "start", "select", "a", "b"
]


def check_button(
    pad_val: ir.Value,
    button: ButtonType,
) -> ir.Value:
    """Check if a value contains the bit corresponding to a specified button.

    Args:
        `pad_val` (`Value`): The 8-bit value to check.
        `button` (`ButtonType`): The button to check for.

    Returns:
        SSA bool value indicating if button bit is present.

    """
    pad_val = _check_or_get_i8_value(pad_val)

    if button not in get_args(ButtonType):
        raise ValueError(f"`button` must be one of {get_args(ButtonType)}")
    return anes.pad_check_button(
        ir.IntegerType.get_signless(1),
        pad_val,
        ir.Attribute.parse(f"#anes.pad_buttons_attr<{button}>"),
    )


def read(port: int) -> ir.Value:
    """Read the controller pad values at specified port.

    Args:
        `port` (`int`): The port of the pad (0 or 1)

    Returns:
        SSA value containing the 8-bit value read from port.

    """
    if port not in (0, 1):
        raise ValueError("expected `port` to be 0 or 1")
    return anes.pad_read(ir.IntegerType.get_signless(8), port)

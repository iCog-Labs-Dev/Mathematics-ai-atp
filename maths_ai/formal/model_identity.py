"""Measured checkpoint identities shared by admission and runtime dispatch."""

import re


def checkpoint_identity(value):
    if not isinstance(value, str) or not re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", value):
        raise ValueError("The runtime has not reported a valid loaded checkpoint digest.")
    return "sha256:" + value.removeprefix("sha256:")


def require_checkpoint(expected, actual):
    expected, actual = checkpoint_identity(expected), checkpoint_identity(actual)
    if expected != actual:
        raise ValueError("The executing worker's checkpoint differs from the admitted model.")
    return actual

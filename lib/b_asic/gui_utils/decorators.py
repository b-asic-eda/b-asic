"""
B-ASIC GUI Decorators Module.
"""

from functools import wraps
from inspect import isfunction
from traceback import format_exc

from qtpy.QtWidgets import QErrorMessage


def handle_error(fn):
    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        try:
            return fn(self, *args, **kwargs)
        except Exception:
            error_msg = f"Unexpected error: {format_exc()}"
            self._window._logger.error(error_msg)
            QErrorMessage(self._window).showMessage(error_msg)

    return wrapper


def decorate_class(decorator):
    def decorate(cls):
        for attr, value in vars(cls).items():
            if isfunction(value):
                setattr(cls, attr, decorator(value))
        return cls

    return decorate

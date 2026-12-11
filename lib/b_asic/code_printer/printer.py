"""
Module for generating code for described architectures.
"""

import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable
from inspect import Parameter, signature
from pathlib import Path
from typing import TYPE_CHECKING

from b_asic.data_type import DataType

if TYPE_CHECKING:
    from b_asic.architecture import Architecture, Memory, ProcessingElement

WLS = list[tuple[int, int]]
CODE = tuple[str, ...]


class _Unset:
    """Distinguish omitted print options from explicit values such as None."""


_UNSET = _Unset()


class Printer(ABC):
    """
    Base class for code generators.

    Subclasses implement target-specific output.

    Parameters
    ----------
    arch : :class:`~b_asic.architecture.Architecture`, optional
        Default architecture. May instead be supplied to :meth:`print`.
    dt : :class:`~b_asic.data_type.DataType`, optional
        Default data type. May instead be supplied to :meth:`print`.
    path : str | Path, optional
        Default output directory. Defaults to the current directory.
    **kwargs
        Default printer-specific settings. Explicit options passed to
        :meth:`print` override these defaults for that call only.
    """

    CUSTOM_PRINTER_PREFIX = "generic"

    def __init__(
        self,
        *,
        arch: "Architecture | None" = None,
        dt: DataType | None = None,
        path: str | Path = Path(),
        **kwargs,
    ) -> None:
        if dt is None:
            self._dt = None
        else:
            self.set_data_type(dt)
        self._print_defaults = {"arch": arch, "path": path, **kwargs}

    def _resolve_print_options(self, **kwargs) -> dict:
        """Merge constructor defaults with explicitly supplied print options."""
        return self._print_defaults | {
            key: value for key, value in kwargs.items() if value is not _UNSET
        }

    @abstractmethod
    def print(
        self,
        *,
        arch: "Architecture | _Unset" = _UNSET,
        path: str | Path | _Unset = _UNSET,
        dt: DataType | None = None,
        **kwargs,
    ) -> None:
        """
        Write generated files for an :class:`~b_asic.architecture.Architecture`.

        Parameters
        ----------
        arch : :class:`~b_asic.architecture.Architecture`
            Architecture instance to generate code for. Defaults to the
            constructor setting. Must be supplied in one of the two calls.
        path : str | Path, optional
            Output directory. Defaults to the constructor setting.
        dt : :class:`~b_asic.data_type.DataType`, optional
            Data type override for this call only.
        **kwargs
            Optional printer-specific settings used by subclasses. Explicit
            values, including ``False`` and ``None``, override constructor
            defaults for this call only.
        """
        raise NotImplementedError

    @abstractmethod
    def print_Architecture(self, arch: "Architecture", **kwargs) -> str | None:
        raise NotImplementedError

    @abstractmethod
    def print_Memory(self, mem: "Memory", **kwargs) -> str | None:
        raise NotImplementedError

    @abstractmethod
    def print_ProcessingElement(self, pe: "ProcessingElement", **kwargs) -> str | None:
        raise NotImplementedError

    @abstractmethod
    def print_default(self, **kwargs) -> tuple[WLS, CODE]:
        raise NotImplementedError

    def print_operation(self, pe: "ProcessingElement", **kwargs) -> CODE:
        """Find and call the appropriate print method for the operation and apply casts per output signal."""
        type_suffix = f"_{self.num_repr()}_{'complex' if self.is_complex else 'real'}"
        operation = pe.operation_type.__name__
        printer = getattr(self, f"print_{operation}{type_suffix}", None)
        if printer is None:
            printer = getattr(self, f"print_{operation}", None)
        wls, arith_code = self._operation_body(pe, type_suffix, printer, **kwargs)
        return self._apply_output_casts(pe, wls, arith_code, **kwargs)

    def _operation_body(
        self,
        pe: "ProcessingElement",
        type_suffix: str,
        printer: Callable[..., tuple[WLS, CODE]] | None,
        /,
        **kwargs,
    ) -> tuple[WLS, CODE]:
        """Resolve operation-provided hooks before falling back to editable code."""
        if printer is None:
            printer = getattr(
                pe.operation_type, self.CUSTOM_PRINTER_PREFIX + type_suffix, None
            )
        args: tuple = (pe,)
        if printer is None:
            printer = getattr(pe.operation_type, self.CUSTOM_PRINTER_PREFIX, None)
            args = (pe, self._dt)
        if printer is None:
            printer, args = self.print_default, ()
        if kwargs:
            # Legacy hooks need not accept options. New hooks with **kwargs
            # receive all options and decide for themselves which ones apply.
            params = signature(printer).parameters
            if not any(p.kind == Parameter.VAR_KEYWORD for p in params.values()):
                options = list(params.values())[len(args) :]
                kwargs = {
                    p.name: kwargs[p.name]
                    for p in options
                    if p.name in kwargs
                    and p.kind
                    in (Parameter.KEYWORD_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
                }
        wls, code = printer(*args, **kwargs)
        if not code[-1].strip():
            warnings.warn(
                f"No printing function found that emits arithmetic for {pe.operation_type.__name__} "
                f"({type_suffix.lstrip('_')}) in processing element {pe.entity_name!r}. "
                "The arithmetic body is empty; provide your own implementation.",
                UserWarning,
                stacklevel=3,
            )
        return wls, code

    def _apply_output_casts(
        self, pe: "ProcessingElement", wls: WLS, arith_code: CODE, **kwargs
    ) -> CODE:
        result = list(arith_code)

        # Apply casts for each output signal, if necessary.
        for i, wl in enumerate(wls):
            cast_code = self.print_cast(wl, i, pe, **kwargs)
            result = [r + c for r, c in zip(result, cast_code, strict=True)]
        return tuple(result)

    @abstractmethod
    def print_cast(
        self, wl: tuple[int, int], port_number: int, pe: "ProcessingElement", **kwargs
    ) -> CODE:
        """Generate quantization and overflow code for a single output signal."""
        raise NotImplementedError

    def num_repr(self) -> str:
        return self._dt.num_repr.name.lower()

    @property
    def is_real(self) -> bool:
        return not self._dt.is_complex

    @property
    def is_complex(self) -> bool:
        return self._dt.is_complex

    def set_data_type(self, dt: DataType):
        self._dt = dt

    @property
    def type_str(self):
        return self._dt.type_str

    @property
    def _slv_type_str(self) -> str:
        return self._dt.slv_type_str

    @property
    def int_bits(self) -> int:
        return self._dt.int_bits

    @property
    def frac_bits(self) -> int:
        return self._dt.frac_bits

    @property
    def exp_bits(self) -> int:
        return self._dt.exp_bits

    @property
    def man_bits(self) -> int:
        return self._dt.man_bits

    @property
    def bits(self) -> int:
        return self._dt.bits

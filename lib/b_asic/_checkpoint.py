"""Shared file handling for data-only B-ASIC checkpoints."""

import json
from os import PathLike
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Self

from b_asic._version import version

_SCHEMA = 1


def write_file(path: Path, text: str) -> None:
    """Replace the destination only after successfully writing and closing."""
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as temp:
        temp.write(text.encode("utf-8"))
        temp.close()  # Windows requires a closed file before replacement.
        Path(temp.name).replace(path)


def _unique_keys(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("Duplicate key in B-ASIC checkpoint")
    return record


class Checkpoint:
    """Common persistence API, independent of the GUI and solver backends."""

    _extension: str

    def save(self, path: str | PathLike[str]) -> Path:
        """Save a native checkpoint, appending the stage suffix if omitted."""
        from b_asic._serialization import encode_design  # noqa: PLC0415

        target = Path(path)
        if not target.suffix:
            target = target.with_suffix(self._extension)
        elif target.suffix.lower() != self._extension:
            raise ValueError(f"Expected a {self._extension} filename, got {target}")
        document = {
            "format": "B-ASIC",
            "schema_version": _SCHEMA,
            "b_asic_version": version,
            "kind": type(self).__name__,
            "design": encode_design(self),
        }
        write_file(target, json.dumps(document, indent=2, allow_nan=False) + "\n")
        return target

    @classmethod
    def load(cls, path: str | PathLike[str]) -> Self:
        """Load a checkpoint of this stage without executing scripts or solvers."""
        from b_asic._serialization import decode_design  # noqa: PLC0415

        source = Path(path)
        if not source.suffix:
            source = source.with_suffix(cls._extension)
        document = json.loads(
            source.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys
        )
        if not isinstance(document, dict) or document.get("format") != "B-ASIC":
            raise ValueError("Not a B-ASIC checkpoint")
        if document.get("schema_version") != _SCHEMA:
            raise ValueError(
                f"Unsupported checkpoint schema: {document.get('schema_version')}"
            )
        kind = document.get("kind")
        if kind != cls.__name__:
            raise ValueError(f"Expected {cls.__name__}, but the file contains {kind}")
        try:
            return decode_design(cls, document["design"])
        except (
            LookupError,
            TypeError,
            AttributeError,
            ValueError,
            ArithmeticError,
            StopIteration,
        ) as error:
            raise ValueError(f"Invalid {kind} checkpoint: {error}") from error

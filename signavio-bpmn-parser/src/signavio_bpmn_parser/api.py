"""Top-level, user-facing entry point."""

from __future__ import annotations

from .loader import Source, iter_rows
from .models import ProcessReport
from .parser import parse_rows


def parse_report(source: Source, *, sheet_name: str | None = None) -> ProcessReport:
    """Parse a Signavio attribute report export into a :class:`ProcessReport`.

    ``source`` may be:

    * a filesystem path (``str`` or ``pathlib.Path``)
    * an ``http://``/``https://`` URL (``str``)
    * an in-memory ``io.BytesIO`` (or any binary stream with ``.read()``)
    * raw ``bytes`` of an ``.xlsx`` file

    ``sheet_name`` overrides worksheet auto-detection (by default, a sheet
    whose name contains "characteristics" is preferred, falling back to the
    first sheet).
    """

    rows = iter_rows(source, sheet_name=sheet_name)
    return parse_rows(rows)

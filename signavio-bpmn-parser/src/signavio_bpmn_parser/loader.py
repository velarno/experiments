"""Turn a user-supplied source into raw worksheet rows.

Accepted sources:

* a filesystem path (``str`` or ``pathlib.Path``)
* an ``http://``/``https://`` URL (``str``)
* an in-memory ``io.BytesIO`` (or any ``bytes``-producing binary stream)
* raw ``bytes``

This module's only job is "get bytes, open workbook, hand back rows" --
it does not know anything about BPMN or Signavio's column layout.
"""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import openpyxl
from openpyxl.worksheet.worksheet import Worksheet

from .exceptions import SourceLoadError, WorkbookFormatError

Source = str | Path | io.BytesIO | bytes

_URL_SCHEMES = {"http", "https"}
_URL_TIMEOUT_SECONDS = 30


def _is_url(value: str) -> bool:
    return urlparse(value).scheme in _URL_SCHEMES


def _read_url(url: str) -> bytes:
    try:
        with urllib.request.urlopen(url, timeout=_URL_TIMEOUT_SECONDS) as response:  # noqa: S310
            return response.read()
    except Exception as exc:  # pragma: no cover - network-dependent errors vary by platform
        raise SourceLoadError(f"could not fetch workbook from URL {url!r}: {exc}") from exc


def _read_path(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise SourceLoadError(f"could not read workbook from path {path!r}: {exc}") from exc


def load_bytes(source: Source) -> bytes:
    """Resolve any accepted source type into raw workbook bytes."""

    if isinstance(source, bytes):
        return source
    if isinstance(source, io.BytesIO) or (hasattr(source, "read") and not isinstance(source, (str, Path))):
        if hasattr(source, "seekable") and source.seekable():
            source.seek(0)
        data = source.read()
        if not isinstance(data, bytes):
            raise SourceLoadError("binary stream source did not yield bytes")
        return data
    if isinstance(source, Path):
        return _read_path(source)
    if isinstance(source, str):
        if _is_url(source):
            return _read_url(source)
        return _read_path(Path(source))
    raise SourceLoadError(f"unsupported source type: {type(source)!r}")


def open_workbook(source: Source):
    """Load an openpyxl workbook (read-only, values only) from any source."""

    data = load_bytes(source)
    try:
        return openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except Exception as exc:
        raise WorkbookFormatError(f"could not open workbook as an .xlsx file: {exc}") from exc


def select_worksheet(workbook, sheet_name: str | None = None) -> Worksheet:
    """Pick the worksheet to parse.

    Signavio attribute reports normally have a single sheet, but a caller
    may pass ``sheet_name`` explicitly or the workbook may contain several
    sheets (e.g. hand-edited exports); we fall back to a sheet whose name
    contains "characteristics", then to the first sheet.
    """

    if sheet_name is not None:
        try:
            return workbook[sheet_name]
        except KeyError as exc:
            raise WorkbookFormatError(f"worksheet {sheet_name!r} not found in workbook") from exc

    if not workbook.sheetnames:
        raise WorkbookFormatError("workbook has no worksheets")

    for name in workbook.sheetnames:
        if "characteristic" in name.casefold():
            return workbook[name]

    return workbook[workbook.sheetnames[0]]


def iter_rows(source: Source, sheet_name: str | None = None) -> list[tuple]:
    """Load ``source`` and return all worksheet rows as tuples of cell values."""

    workbook = open_workbook(source)
    try:
        worksheet = select_worksheet(workbook, sheet_name)
        return list(worksheet.iter_rows(values_only=True))
    finally:
        workbook.close()

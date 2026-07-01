from __future__ import annotations

import io
from pathlib import Path

import pytest

from signavio_bpmn_parser.exceptions import SourceLoadError, WorkbookFormatError
from signavio_bpmn_parser.loader import iter_rows, load_bytes, open_workbook, select_worksheet


def test_load_bytes_passthrough():
    assert load_bytes(b"abc") == b"abc"


def test_load_bytes_from_bytesio_rewinds_stream():
    stream = io.BytesIO(b"hello")
    stream.read()  # exhaust it first
    assert load_bytes(stream) == b"hello"


def test_load_bytes_from_path(tmp_path: Path):
    file_path = tmp_path / "data.xlsx"
    file_path.write_bytes(b"xlsx-bytes")
    assert load_bytes(file_path) == b"xlsx-bytes"


def test_load_bytes_from_str_path(tmp_path: Path):
    file_path = tmp_path / "data.xlsx"
    file_path.write_bytes(b"xlsx-bytes")
    assert load_bytes(str(file_path)) == b"xlsx-bytes"


def test_load_bytes_missing_path_raises(tmp_path: Path):
    with pytest.raises(SourceLoadError):
        load_bytes(tmp_path / "missing.xlsx")


def test_load_bytes_unsupported_type_raises():
    with pytest.raises(SourceLoadError):
        load_bytes(12345)  # type: ignore[arg-type]


def test_load_bytes_from_url(monkeypatch: pytest.MonkeyPatch):
    class _FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

        def read(self) -> bytes:
            return b"from-url"

    monkeypatch.setattr(
        "signavio_bpmn_parser.loader.urllib.request.urlopen",
        lambda url, timeout=30: _FakeResponse(),
    )
    assert load_bytes("https://example.com/report.xlsx") == b"from-url"


def test_load_bytes_url_failure_raises_source_load_error(monkeypatch: pytest.MonkeyPatch):
    def _boom(url, timeout=30):
        raise OSError("network down")

    monkeypatch.setattr("signavio_bpmn_parser.loader.urllib.request.urlopen", _boom)
    with pytest.raises(SourceLoadError):
        load_bytes("https://example.com/report.xlsx")


def test_open_workbook_rejects_garbage_bytes():
    with pytest.raises(WorkbookFormatError):
        open_workbook(b"not an xlsx file")


def test_select_worksheet_prefers_characteristics_sheet(sample_workbook_bytes: bytes):
    workbook = open_workbook(sample_workbook_bytes)
    try:
        worksheet = select_worksheet(workbook)
        assert worksheet.title == "Process characteristics"
    finally:
        workbook.close()


def test_select_worksheet_explicit_name(sample_workbook_bytes: bytes):
    workbook = open_workbook(sample_workbook_bytes)
    try:
        worksheet = select_worksheet(workbook, sheet_name="Process characteristics")
        assert worksheet.title == "Process characteristics"
    finally:
        workbook.close()


def test_select_worksheet_missing_explicit_name_raises(sample_workbook_bytes: bytes):
    workbook = open_workbook(sample_workbook_bytes)
    try:
        with pytest.raises(WorkbookFormatError):
            select_worksheet(workbook, sheet_name="Does Not Exist")
    finally:
        workbook.close()


def test_iter_rows_returns_tuples(sample_workbook_bytes: bytes):
    rows = iter_rows(sample_workbook_bytes)
    assert isinstance(rows, list)
    assert rows[0][0] == "Report: "

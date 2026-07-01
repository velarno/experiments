"""The untyped-to-typed boundary for a single worksheet row.

``RawRow`` is the only place in the library that trusts spreadsheet cell
values as-is. Everything downstream of :meth:`RawRow.model_validate`
operates on validated, string-typed data -- callers never see ``None``
where a name is required, nor raw ``Any`` values from openpyxl.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .exceptions import WorkbookFormatError
from .models import ReportMeta

REQUIRED_HEADER_COLUMNS = ("Diagram", "Element", "Element type")


class RawRow(BaseModel):
    """One data row of a Signavio "attribute report" export, by column name."""

    model_config = ConfigDict(populate_by_name=True, str_strip_whitespace=True, extra="ignore")

    diagram: str = Field(alias="Diagram")
    element: str = Field(alias="Element")
    element_type: str = Field(alias="Element type")
    description: str | None = Field(default=None, alias="Description")
    accountable: str | None = Field(default=None, alias="accountable")
    business_area: str | None = Field(default=None, alias="Business Area")
    business_capability: str | None = Field(default=None, alias="Business capability")
    consulted: str | None = Field(default=None, alias="consulted")
    global_process_owner: str | None = Field(default=None, alias="Global Process Owner")
    informed: str | None = Field(default=None, alias="informed")
    it_system_automatic: str | None = Field(default=None, alias="IT System (automatic)")
    it_system_manual: str | None = Field(default=None, alias="IT System (manually)")
    kpis: str | None = Field(default=None, alias="KPIs")
    level: str | None = Field(default=None, alias="Level")
    local_process: str | None = Field(default=None, alias="Local Process")
    related_documents: str | None = Field(default=None, alias="Related documents")
    risk: str | None = Field(default=None, alias="Risk")
    risks: str | None = Field(default=None, alias="Risks")
    sap_sub_module: str | None = Field(default=None, alias="SAP sub-module")

    @model_validator(mode="before")
    @classmethod
    def _stringify_cells(cls, data: object) -> object:
        """Coerce every incoming cell value to ``str | None``.

        openpyxl hands back whatever Excel stored (numbers, dates, bools);
        this model only deals in text, so normalise at the door instead of
        special-casing types further down the pipeline.
        """

        if not isinstance(data, dict):
            return data
        return {key: (None if value is None else str(value)) for key, value in data.items()}


def find_header_row(rows: Sequence[tuple], required_columns: Sequence[str] = REQUIRED_HEADER_COLUMNS) -> int:
    """Locate the index of the column-header row within raw worksheet rows.

    Signavio exports prefix the data table with a handful of "Report:",
    "Date:", ... metadata rows, so the header is not always row 0.
    """

    required = set(required_columns)
    for idx, row in enumerate(rows):
        cells = {str(cell).strip() for cell in row if cell is not None}
        if required <= cells:
            return idx
    raise WorkbookFormatError(
        f"could not locate a header row containing columns {sorted(required)}"
    )


def rows_to_mappings(rows: Sequence[tuple], header_row_index: int) -> Iterator[dict[str, object]]:
    """Yield each data row (after the header) as a ``{column: value}`` mapping."""

    header = rows[header_row_index]
    columns = [str(cell).strip() if cell is not None else None for cell in header]
    for raw in rows[header_row_index + 1 :]:
        if raw is None or all(value is None for value in raw):
            continue
        yield {col: val for col, val in zip(columns, raw) if col is not None}


def parse_report_meta(rows: Sequence[tuple], header_row_index: int) -> ReportMeta:
    """Parse the "Report:"/"Date:"/... key-value block above the header row."""

    labels: dict[str, str] = {}
    for row in rows[:header_row_index]:
        if not row:
            continue
        label = row[0]
        value = row[1] if len(row) > 1 else None
        if label is None:
            continue
        key = str(label).strip().rstrip(":").casefold()
        if value is not None:
            labels[key] = str(value).strip()

    return ReportMeta(
        report_title=labels.get("report"),
        generated_on=labels.get("date"),
        generated_at_time=labels.get("time"),
        generated_by=labels.get("user"),
        workspace=labels.get("workspace"),
    )

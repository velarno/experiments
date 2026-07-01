"""Exceptions raised by signavio_bpmn_parser."""

from __future__ import annotations


class SignavioParserError(Exception):
    """Base class for all errors raised by this library."""


class SourceLoadError(SignavioParserError):
    """The input source (path, URL or bytes) could not be read."""


class WorkbookFormatError(SignavioParserError):
    """The workbook does not look like a Signavio attribute report export."""


class DiagramNotFoundError(SignavioParserError):
    """No diagram matches the requested name."""

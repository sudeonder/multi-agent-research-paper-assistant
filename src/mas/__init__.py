"""Multi-Agent Research Paper Assistant."""

from mas.ingest import Figure, PaperDoc, ingest_pdf
from mas.report import ConsolidatedReport, build_report, write_deliverables

__all__ = [
    "Figure",
    "PaperDoc",
    "ingest_pdf",
    "ConsolidatedReport",
    "build_report",
    "write_deliverables",
]

"""CSV export of findings."""
import csv
import io

LABEL = {
    "satisfied": "Satisfied",
    "partial": "Partially satisfied",
    "not_satisfied": "Not satisfied",
    "error": "Needs manual review",
}


def _safe(v: object) -> str:
    """Neutralise spreadsheet formula injection from document-derived text."""
    s = str(v)
    return "'" + s if s[:1] in ("=", "+", "-", "@", "\t", "\r") else s


def findings_csv(st: dict) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["ID", "Section", "Requirement", "Status", "Evidence pages", "Evidence", "Reason"])
    for f in st["findings"]:
        w.writerow([_safe(x) for x in (
            f["id"], f["section"], f["requirement"], LABEL.get(f["status"], f["status"]),
            ", ".join(map(str, f["pages"])), f["evidence"], f["reason"])])
    return "\ufeff" + buf.getvalue()   # BOM so Excel opens UTF-8 correctly

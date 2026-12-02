"""'Report to IT' log (objective P6). One CSV row per reported case.
Privacy by design: only the link, verdict, reasons, risk level and a staff role are stored; never passwords,
card numbers or guest names. (Week 6 plan: add a hash chain so edits to the file can be detected.)"""
import csv
from datetime import datetime, timezone
from pathlib import Path

RISKY_START = ("=", "+", "-", "@", "\t")


def _cell(text: str) -> str:
    """One line per case and no spreadsheet formula: a cell starting with = + - @ gets a leading ' (CSV injection)."""
    text = text.replace("\n", " ").replace("\r", " ").strip()
    return "'" + text if text.startswith(RISKY_START) else text


COLUMNS = ["timestamp_utc", "staff_role", "link", "verdict", "reasons", "risk_level", "check_a", "check_b"]


def append(path, link: str, verdict, risk_level: str, staff_role: str = "front desk", max_len: int = 2048) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "staff_role": staff_role,
        "link": _cell(link)[:max_len],
        "verdict": verdict.label,
        "reasons": _cell(" | ".join(verdict.reasons)),
        "risk_level": risk_level,
        "check_a": verdict.sources.get("Check A (link check)", ""),
        "check_b": verdict.sources.get("Check B (PhishNet-Guard)", ""),
    }
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row


def read(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

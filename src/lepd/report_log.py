"""'Report to IT' log (objective P6). One CSV row per reported case.
Privacy by design: only the link, verdict, reasons, risk level and a staff role are stored; never passwords,
card numbers or guest names.

Week 5 hardening:
* Hash chain: every row stores the SHA-256 of the previous row (prev_hash) and of itself (row_hash). Editing,
  deleting or re-ordering a row breaks the chain, and verify() names the first broken row. The chain has no secret
  key, so someone who rewrites the whole file could rebuild it; the manager therefore notes the last row_hash shown
  on the Report log tab when reviewing (an outside anchor). This is tamper-evidence, not tamper-proofing.
* Retention: purge_older_than() keeps only rows newer than the retention period in settings.json (90 days by
  default); the first kept row keeps its prev_hash, so the chain of the kept rows still verifies."""
import csv
import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

RISKY_START = ("=", "+", "-", "@", "\t")
GENESIS = "0" * 64                    # prev_hash of the very first row
DATA_COLUMNS = ["timestamp_utc", "staff_role", "link", "verdict", "reasons", "risk_level", "check_a", "check_b"]
COLUMNS = DATA_COLUMNS + ["prev_hash", "row_hash"]
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


def _cell(text: str) -> str:
    """One line per case and no spreadsheet formula: a cell starting with = + - @ gets a leading ' (CSV injection)."""
    text = text.replace("\n", " ").replace("\r", " ").strip()
    return "'" + text if text.startswith(RISKY_START) else text


def row_hash(row: dict, prev_hash: str) -> str:
    """SHA-256 over the previous hash and the data fields of this row, in a fixed order."""
    payload = prev_hash + "\x1f" + "\x1f".join(str(row.get(c, "")) for c in DATA_COLUMNS)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


def append(path, link: str, verdict, risk_level: str, staff_role: str = "front desk", max_len: int = 2048) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    old = read(path)
    if old and "row_hash" not in old[0]:
        raise ValueError("This log was written before Week 5 (no hash chain). Archive it and start a new log.")
    row = {
        "timestamp_utc": datetime.now(timezone.utc).strftime(TIME_FORMAT),
        "staff_role": _cell(staff_role),
        "link": _cell(link)[:max_len],
        "verdict": verdict.label,
        "reasons": _cell(" | ".join(verdict.reasons)),
        "risk_level": _cell(risk_level),
        "check_a": verdict.sources.get("Check A (link check)", ""),
        "check_b": next((s for k, s in verdict.sources.items() if k.startswith("Check B")), ""),
    }
    row["prev_hash"] = old[-1]["row_hash"] if old else GENESIS
    row["row_hash"] = row_hash(row, row["prev_hash"])
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row


def verify(path) -> tuple[bool, str]:
    """(True, message) if every row hash and every link to the previous row is intact, else (False, first problem)."""
    rows = read(path)
    if not rows:
        return True, "The log is empty."
    if "row_hash" not in rows[0]:
        return False, "The log has no hash chain (written before Week 5)."
    for i, r in enumerate(rows, start=2):                 # line 1 is the header
        if r["row_hash"] != row_hash(r, r["prev_hash"]):
            return False, f"Line {i} was changed after it was saved."
        if i > 2 and r["prev_hash"] != rows[i - 3]["row_hash"]:
            return False, f"A line before line {i} was deleted, added or moved."
    return True, f"All {len(rows)} rows are intact. Last row hash: {rows[-1]['row_hash'][:16]}..."


def purge_older_than(path, days: int, now: datetime | None = None) -> int:
    """Retention rule: delete rows older than `days`. Returns the number of rows removed."""
    path = Path(path)
    rows = read(path)
    now = now or datetime.now(timezone.utc)
    limit = now - timedelta(days=days)
    keep = [r for r in rows if datetime.strptime(r["timestamp_utc"], TIME_FORMAT).replace(tzinfo=timezone.utc) >= limit]
    if len(keep) != len(rows):
        _write(path, keep)
    return len(rows) - len(keep)

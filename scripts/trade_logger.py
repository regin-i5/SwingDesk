#!/usr/bin/env python3
"""Crash-Safe Structured Execution Logger for the Hourly Paper Trading Engine.

Writes every run's audit trail to three destinations:
  1. Rolling JSON (latest 50 runs, newest first): docs/data/execution_logs.json
  2. Daily plain-text audit log (auto-pruned >14 days): docs/logs/YYYY-MM-DD.log
  3. GitHub Actions Step Summary ($GITHUB_STEP_SUMMARY) when running in CI.
"""

from __future__ import annotations

import json
import os
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_EXECUTION_LOGS_PATH = ROOT_DIR / "docs" / "data" / "execution_logs.json"
DEFAULT_LOGS_DIR = ROOT_DIR / "docs" / "logs"

SCHEDULED_SLOTS_IST = (
    (9, 35),
    (10, 35),
    (11, 35),
    (12, 35),
    (13, 35),
    (14, 35),
    (15, 35),
)
MAX_ROLLING_RUNS = 50
LOG_RETENTION_DAYS = 14


def compute_nearest_scheduled_slot(started_at_ist: datetime) -> tuple[str, float]:
    """Return (nearest_slot_label, cron_lag_minutes) against the hourly :35 IST schedule."""
    candidates = [
        started_at_ist.replace(hour=h, minute=m, second=0, microsecond=0)
        for h, m in SCHEDULED_SLOTS_IST
    ]
    nearest = min(candidates, key=lambda dt: abs((started_at_ist - dt).total_seconds()))
    lag_mins = round((started_at_ist - nearest).total_seconds() / 60.0, 1)
    return nearest.strftime("%H:%M IST"), lag_mins


class TradeRunLogger:
    """Collects per-stock evaluation outcomes during a paper-trade run and flushes safely."""

    def __init__(
        self,
        started_at_ist: datetime | None = None,
        execution_logs_path: Path = DEFAULT_EXECUTION_LOGS_PATH,
        logs_dir: Path = DEFAULT_LOGS_DIR,
        dry_run: bool = False,
    ) -> None:
        self.started_at = (started_at_ist or datetime.now(IST)).astimezone(IST)
        self.execution_logs_path = execution_logs_path
        self.logs_dir = logs_dir
        self.dry_run = dry_run

        gh_run_id = os.environ.get("GITHUB_RUN_ID", "").strip()
        self.run_id = gh_run_id if gh_run_id else f"local_{self.started_at.strftime('%Y%m%d_%H%M%S')}"
        self.trigger = os.environ.get("GITHUB_EVENT_NAME", "").strip() or "local"
        self.scheduled_slot_ist, self.cron_lag_mins = compute_nearest_scheduled_slot(self.started_at)

        self.evaluations: list[dict[str, Any]] = []
        self.error_detail: dict[str, str] | None = None
        self.note: str | None = None

    def add_evaluation(self, evaluation: dict[str, Any]) -> None:
        self.evaluations.append(evaluation)

    def set_note(self, note: str) -> None:
        self.note = note

    def set_fatal_error(self, exc: BaseException) -> None:
        tb_lines = traceback.format_exception(type(exc), exc, exc.__traceback__)
        tb_tail = "".join(tb_lines)[-2000:]
        self.error_detail = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback_tail": tb_tail.strip(),
        }

    def build_run_record(self, finished_at_ist: datetime | None = None) -> dict[str, Any]:
        finished = (finished_at_ist or datetime.now(IST)).astimezone(IST)
        duration_sec = round(max(0.0, (finished - self.started_at).total_seconds()), 2)

        counts = {
            "scanned": len(self.evaluations),
            "entries_hit": 0,
            "entries_not_hit": 0,
            "entries_missed": 0,
            "exits_hit": 0,
            "data_errors": 0,
        }
        for ev in self.evaluations:
            outcome = ev.get("outcome", "")
            if outcome in ("ENTRY_HIT", "T2_HIT"):
                counts["entries_hit"] += 1
            elif outcome == "ENTRY_NOT_HIT":
                counts["entries_not_hit"] += 1
            elif outcome in ("ENTRY_MISSED", "T2_MISSED"):
                counts["entries_missed"] += 1
            elif outcome == "EXIT_HIT":
                counts["exits_hit"] += 1
            elif outcome == "DATA_FETCH_FAILED":
                counts["data_errors"] += 1

        if self.error_detail is not None:
            status = "FAILED"
        elif counts["data_errors"] > 0:
            status = "PARTIAL_WARN"
        else:
            status = "SUCCESS"

        note = self.note
        if note is None and status == "SUCCESS" and counts["scanned"] == 0:
            note = "0 READY NOW stocks to monitor — hourly cron check completed cleanly."

        return {
            "run_id": self.run_id,
            "started_at_ist": self.started_at.isoformat(timespec="seconds"),
            "finished_at_ist": finished.isoformat(timespec="seconds"),
            "started_at_display": self.started_at.strftime("%d %b %Y, %I:%M %p IST"),
            "date_ist": self.started_at.strftime("%Y-%m-%d"),
            "duration_sec": duration_sec,
            "trigger": self.trigger,
            "scheduled_slot_ist": self.scheduled_slot_ist,
            "cron_lag_mins": self.cron_lag_mins,
            "status": status,
            "summary_counts": counts,
            "note": note,
            "error_detail": self.error_detail,
            "stock_evaluations": self.evaluations,
        }

    def flush(self, finished_at_ist: datetime | None = None) -> dict[str, Any]:
        """Write JSON rolling log, daily text log, and GitHub Step Summary (unless dry_run)."""
        record = self.build_run_record(finished_at_ist=finished_at_ist)
        if self.dry_run:
            return record

        self._write_rolling_json(record)
        self._append_daily_text_log(record)
        self._prune_old_daily_logs()
        self._write_github_step_summary(record)
        return record

    def _write_rolling_json(self, record: dict[str, Any]) -> None:
        self.execution_logs_path.parent.mkdir(parents=True, exist_ok=True)
        existing_runs: list[dict[str, Any]] = []
        if self.execution_logs_path.is_file():
            try:
                loaded = json.loads(self.execution_logs_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("runs"), list):
                    existing_runs = loaded["runs"]
            except Exception:
                existing_runs = []

        updated_runs = [record, *existing_runs][:MAX_ROLLING_RUNS]
        payload = {
            "meta": {
                "updated_at_ist": record["finished_at_ist"],
                "max_runs": MAX_ROLLING_RUNS,
                "total_runs_stored": len(updated_runs),
            },
            "runs": updated_runs,
        }
        tmp = self.execution_logs_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(self.execution_logs_path)

    def _append_daily_text_log(self, record: dict[str, Any]) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.logs_dir / f"{record['date_ist']}.log"
        c = record["summary_counts"]
        lag_str = f"{record['cron_lag_mins']:+.1f}m"
        lines = [
            "=" * 78,
            f"[{record['started_at_display']}] RUN={record['run_id']} | TRIGGER={record['trigger']} | STATUS={record['status']}",
            f"Slot={record['scheduled_slot_ist']} (lag {lag_str}) | Duration={record['duration_sec']}s | "
            f"Scanned={c['scanned']} Hits={c['entries_hit']} NotHit={c['entries_not_hit']} "
            f"Missed={c['entries_missed']} Exits={c['exits_hit']} Errors={c['data_errors']}",
        ]
        if record.get("note"):
            lines.append(f"Note: {record['note']}")

        for ev in record["stock_evaluations"]:
            cc = ev.get("candles_checked", {})
            c_range = cc.get("range_ist") or "none"
            lines.append(
                f"  - {ev['symbol']:<12} [{ev['outcome']}] {ev['prev_state']} -> {ev['new_state']} | "
                f"LTP={ev.get('ltp')} TargetEntry={ev.get('target_entry')} Candles={cc.get('count', 0)} ({c_range}) | "
                f"{ev.get('detail_note', '')}"
            )

        if record.get("error_detail"):
            err = record["error_detail"]
            lines.append(f"FATAL ERROR: {err['type']}: {err['message']}")
            lines.append(err["traceback_tail"])

        lines.append("")
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")

    def _prune_old_daily_logs(self) -> None:
        if not self.logs_dir.exists():
            return
        cutoff_date = self.started_at.date() - timedelta(days=LOG_RETENTION_DAYS)
        for p in self.logs_dir.glob("*.log"):
            try:
                file_date = datetime.strptime(p.stem, "%Y-%m-%d").date()
                if file_date < cutoff_date:
                    p.unlink(missing_ok=True)
            except ValueError:
                continue

    def _write_github_step_summary(self, record: dict[str, Any]) -> None:
        summary_path_str = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
        if not summary_path_str:
            return
        c = record["summary_counts"]
        lag_str = f"{record['cron_lag_mins']:+.1f}m"
        md = [
            f"### Paper Trade Run — `{record['status']}`",
            "",
            f"- **Run ID:** `{record['run_id']}` | **Trigger:** `{record['trigger']}`",
            f"- **Time (IST):** {record['started_at_display']} (Slot `{record['scheduled_slot_ist']}`, Lag `{lag_str}`, Duration `{record['duration_sec']}s`)",
            f"- **Summary:** Scanned `{c['scanned']}` | Entries Hit `{c['entries_hit']}` | Not Hit `{c['entries_not_hit']}` | Missed `{c['entries_missed']}` | Exits `{c['exits_hit']}` | Errors `{c['data_errors']}`",
            "",
        ]
        if record.get("note"):
            md.append(f"> {record['note']}\n")

        if record["stock_evaluations"]:
            md.append("| Symbol | Transition | Outcome | LTP | Target Entry | Note |")
            md.append("|---|---|---|---:|---:|---|")
            for ev in record["stock_evaluations"]:
                md.append(
                    f"| {ev['symbol']} | `{ev['prev_state']}` → `{ev['new_state']}` | "
                    f"**{ev['outcome']}** | {ev.get('ltp', '—')} | {ev.get('target_entry', '—')} | "
                    f"{str(ev.get('detail_note', '')).replace('|', '/')} |"
                )
            md.append("")

        if record.get("error_detail"):
            err = record["error_detail"]
            md.extend(
                [
                    "#### Fatal Error Traceback",
                    "```text",
                    f"{err['type']}: {err['message']}",
                    err["traceback_tail"],
                    "```",
                    "",
                ]
            )

        with Path(summary_path_str).open("a", encoding="utf-8") as fh:
            fh.write("\n".join(md) + "\n")

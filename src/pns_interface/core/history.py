"""Persistent history of every pulse ever recorded, across all subjects
and acquisition sessions -- stored as a simple CSV file so it survives
app restarts and can be inspected/opened in Excel if needed.
"""

import csv
from datetime import datetime
from pathlib import Path
import json

FIELDNAMES = ["timestamp", "subject_id", "tau_us", "gradient_axis", "gradient_mT_m", "stimulated",
              "shift_mm"]

# Older layouts, kept so old history files can be migrated instead of
# silently losing every row: before "shift_mm" (6 columns) and before
# "gradient_axis" (5 columns). Rows recorded before the shift existed were
# measured without shift: they get shift_mm = 0.
PRE_SHIFT_FIELDNAMES = ["timestamp", "subject_id", "tau_us", "gradient_axis", "gradient_mT_m",
                        "stimulated"]
LEGACY_FIELDNAMES = ["timestamp", "subject_id", "tau_us", "gradient_mT_m", "stimulated"]

# Two shifts closer than this (mm) are the same position.
SHIFT_TOLERANCE_MM = 1e-6


class PulseHistory:

    def __init__(self, path):
        self.path = Path(path)
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._write_header()
        else:
            self._migrate_if_needed()

    def _write_header(self):
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()

    def _read_header(self):
        with open(self.path, "r", newline="", encoding="utf-8") as f:
            try:
                return next(csv.reader(f))
            except StopIteration:
                return []

    def _migrate_if_needed(self):
        """Bring an existing file's header in line with FIELDNAMES.

        The on-disk header is stale when the file was created before
        "gradient_axis" (5 columns) or "shift_mm" (6 columns) existed, or
        when rows were appended in a newer layout while the header itself
        was never rewritten. Either way, re-derive every
        row from its own column count and rewrite header + data so
        reading the file back is reliable, without discarding any
        previously recorded pulse.
        """
        if self._read_header() == FIELDNAMES:
            return

        records = self._read_raw_rows()
        self._write_header()
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            for record in records:
                writer.writerow(record)

    def _read_raw_rows(self):
        """Read every row by position (ignoring the stored header) and
        normalize it to FIELDNAMES. Rows recorded before "gradient_axis"
        existed get an empty value for it (axis unknown); rows recorded
        before "shift_mm" existed get 0 (no shift).
        """
        with open(self.path, "r", newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))

        records = []
        for values in rows[1:]:  # skip whatever header is on disk
            if not values:
                continue
            if len(values) == len(FIELDNAMES):
                mapping = dict(zip(FIELDNAMES, values))
            elif len(values) == len(PRE_SHIFT_FIELDNAMES):
                mapping = dict(zip(PRE_SHIFT_FIELDNAMES, values))
                mapping["shift_mm"] = "0"
            elif len(values) == len(LEGACY_FIELDNAMES):
                mapping = dict(zip(LEGACY_FIELDNAMES, values))
                mapping["gradient_axis"] = ""
                mapping["shift_mm"] = "0"
            else:
                continue  # genuinely malformed row, drop it
            records.append({name: mapping.get(name, "") for name in FIELDNAMES})
        return records

    def append(self, subject_id, tau_us, gradient_axis, gradient, stimulated, shift_mm=0.0):
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writerow({
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "subject_id": subject_id or "N/A",
                "tau_us": tau_us,
                "gradient_axis": json.dumps(gradient_axis),
                "gradient_mT_m": gradient,
                "stimulated": stimulated,
                "shift_mm": float(shift_mm),
            })

    def load_all(self):
        """Return every recorded pulse, across all subjects and sessions,
        as a list of dicts. Returns [] if nothing has been recorded yet.
        """
        if not self.path.exists():
            return []

        records = []
        with open(self.path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    axis_raw = row.get("gradient_axis") or ""
                    records.append({
                        "timestamp": row["timestamp"],
                        "subject_id": row["subject_id"],
                        "tau_us": float(row["tau_us"]),
                        "gradient_axis": json.loads(axis_raw) if axis_raw else None,
                        "gradient_mT_m": float(row["gradient_mT_m"]),
                        "stimulated": row["stimulated"] == "True",
                        "shift_mm": float(row.get("shift_mm") or 0),
                    })
                except (KeyError, ValueError):
                    continue  # skip malformed rows rather than crash
        return records
    
    def load_for_subject(self, subject_id):
        """Return every recorded pulse for the given subject, across all
        sessions, as a list of dicts. Returns [] if nothing has been
        recorded yet.
        """
        all_records = self.load_all()
        return [r for r in all_records if r["subject_id"] == subject_id]

    def load_for_subject_and_axis(self, subject_id, gradient_axis, tolerance=1e-6, shift_mm=None):
        """Return every recorded pulse for the given subject that was
        also delivered on the given gradient axis (list/tuple of 3
        floats) and, if shift_mm is given, at that shift. Rows recorded
        before the axis was tracked have an unknown axis and are
        excluded, since we can't tell whether they match.
        """
        def matches(record_axis):
            if record_axis is None or len(record_axis) != len(gradient_axis):
                return False
            return all(
                abs(a - b) <= tolerance for a, b in zip(record_axis, gradient_axis)
            )

        return [
            r for r in self.load_for_subject(subject_id)
            if matches(r["gradient_axis"])
            and (shift_mm is None or abs(r["shift_mm"] - shift_mm) <= SHIFT_TOLERANCE_MM)
        ]
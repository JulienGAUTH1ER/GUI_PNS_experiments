"""Persistence layer: JSON file instead of QSettings."""

import json
from pathlib import Path

DEFAULT_SETTINGS = {
    "tau": 400,
    "max_pulses": 40,
    "precision": 2.0,
    "subject_id": "",
    "pulseq_folder": "",
    "save_folder": "",
}


class AppSettings:

    def __init__(self, path=None):
        self.path = Path(path) if path else Path.home() / ".pns_interface_settings.json"
        self._data = dict(DEFAULT_SETTINGS)
        self._load()

    def _load(self):
        if self.path.exists():
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    self._data.update(json.load(f))
            except (json.JSONDecodeError, OSError):
                pass

    def get(self, key, default=None):
        return self._data.get(key, default)

    def set(self, key, value):
        self._data[key] = value
        self._save()

    def _save(self):
        try:
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(self._data, f, indent=2)
        except OSError:
            pass

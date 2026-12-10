"""Persistence layer: JSON file instead of QSettings."""

import json
from pathlib import Path

# Default folders on the scanner host. The Pulseq folder is the one the
# Siemens console reads the sequence from; both are created on demand
# when the first file is written.
DEFAULT_PULSEQ_FOLDER = "C:/Program Files/Siemens/Numaris/Mars/MriCustomer/CustomerSeq/pulseq"
DEFAULT_SAVE_FOLDER = "C:/Temp/bastien/"

DEFAULT_SETTINGS = {
    "tau": 400,
    "max_pulses": 40,
    "precision": 2.0,
    "auto_max_rise_times": 5,
    "subject_id": "",
    "pulseq_folder": DEFAULT_PULSEQ_FOLDER,
    "save_folder": DEFAULT_SAVE_FOLDER,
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
        # The Pulseq / save folders always start at the defaults above:
        # whatever an older settings file may contain for them is ignored. (Browse still lets the user change them for
        # the current session.)
        self._data["pulseq_folder"] = DEFAULT_PULSEQ_FOLDER
        self._data["save_folder"] = DEFAULT_SAVE_FOLDER

    def get(self, key, default=None):
        return self._data.get(key, default)

    def set(self, key, value):
        self._data[key] = value
        self._save()

    def _save(self):
        try:
            data = {k: v for k, v in self._data.items()
                    if k not in ("pulseq_folder", "save_folder")}
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except OSError:
            pass

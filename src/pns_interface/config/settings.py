"""Persistence layer: JSON file instead of QSettings."""

import json
from pathlib import Path

PULSEQ_DIR_NAME = "Pulseq_files"
SAVE_DIR_NAME = "Saved_files"


def _find_project_dir(name):
    """Locate the project's bundled folder called `name`.

    Walks up from this file looking for an existing directory with that
    name (the folders sit next to the inner project folder). If none is
    found, falls back to <project root>/<name>, which gets created on
    demand.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / name
        if candidate.is_dir():
            return candidate
    folder = here.parents[4] / name if len(here.parents) > 4 else here.parents[3] / name
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return folder


DEFAULT_PULSEQ_FOLDER = str(_find_project_dir(PULSEQ_DIR_NAME))
DEFAULT_SAVE_FOLDER = str(_find_project_dir(SAVE_DIR_NAME))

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
        # The Pulseq / save folders always default to the ones bundled in
        # the project: whatever an older settings file may contain for
        # them is ignored. (Browse still lets the user change them for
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

import json

from pns_interface.config.settings import (DEFAULT_PULSEQ_FOLDER, DEFAULT_SAVE_FOLDER,
                                           AppSettings)


def test_default_folders():
    assert DEFAULT_PULSEQ_FOLDER == "C:/Program Files/Siemens/Numaris/Mars/MriCustomer/CustomerSeq/pulseq"
    assert DEFAULT_SAVE_FOLDER == "C:/Temp/bastien/"


def test_saved_folders_are_ignored(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"pulseq_folder": "D:/old", "save_folder": "D:/old"}))
    settings = AppSettings(path)
    assert settings.get("pulseq_folder") == DEFAULT_PULSEQ_FOLDER
    assert settings.get("save_folder") == DEFAULT_SAVE_FOLDER

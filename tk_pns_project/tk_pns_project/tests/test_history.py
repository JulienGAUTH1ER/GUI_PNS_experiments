"""Tests for pns_interface.core.history.PulseHistory."""

from pns_interface.core.history import PulseHistory


def test_new_history_file_starts_empty(tmp_path):
    history = PulseHistory(tmp_path / "history.csv")
    assert history.load_all() == []


def test_append_then_load_roundtrips_data(tmp_path):
    history = PulseHistory(tmp_path / "history.csv")
    history.append(subject_id="Sub01", tau_us=400, gradient=42.5, stimulated=True)
    history.append(subject_id="Sub02", tau_us=600, gradient=38.1, stimulated=False)

    records = history.load_all()
    assert len(records) == 2

    assert records[0]["subject_id"] == "Sub01"
    assert records[0]["tau_us"] == 400.0
    assert records[0]["gradient_mT_m"] == 42.5
    assert records[0]["stimulated"] is True

    assert records[1]["subject_id"] == "Sub02"
    assert records[1]["stimulated"] is False


def test_history_persists_across_instances(tmp_path):
    path = tmp_path / "history.csv"

    PulseHistory(path).append("Sub01", 400, 42.5, True)
    # A brand new PulseHistory pointed at the same file should see it.
    records = PulseHistory(path).load_all()

    assert len(records) == 1
    assert records[0]["subject_id"] == "Sub01"


def test_multiple_subjects_and_taus_accumulate(tmp_path):
    history = PulseHistory(tmp_path / "history.csv")

    history.append("Sub01", 400, 40.0, True)
    history.append("Sub01", 600, 35.0, False)
    history.append("Sub02", 400, 44.0, True)

    records = history.load_all()
    subjects = {r["subject_id"] for r in records}
    taus = {r["tau_us"] for r in records}

    assert subjects == {"Sub01", "Sub02"}
    assert taus == {400.0, 600.0}
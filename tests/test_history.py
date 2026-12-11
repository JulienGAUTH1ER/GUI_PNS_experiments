"""Tests for pns_interface.core.history.PulseHistory."""

from pns_interface.core.history import FIELDNAMES, PulseHistory

X = [1.0, 0.0, 0.0]
YZ = [0.0, 1.0, 1.0]


def test_new_history_file_starts_empty(tmp_path):
    history = PulseHistory(tmp_path / "history.csv")
    assert history.load_all() == []


def test_append_then_load_roundtrips_data(tmp_path):
    history = PulseHistory(tmp_path / "history.csv")
    history.append(subject_id="Sub01", tau_us=400, gradient_axis=X, gradient=42.5, stimulated=True)
    history.append(subject_id="Sub02", tau_us=600, gradient_axis=YZ, gradient=38.1, stimulated=False)

    records = history.load_all()
    assert len(records) == 2

    assert records[0]["subject_id"] == "Sub01"
    assert records[0]["tau_us"] == 400.0
    assert records[0]["gradient_axis"] == X
    assert records[0]["gradient_mT_m"] == 42.5
    assert records[0]["stimulated"] is True

    assert records[1]["subject_id"] == "Sub02"
    assert records[1]["gradient_axis"] == YZ
    assert records[1]["stimulated"] is False


def test_history_persists_across_instances(tmp_path):
    path = tmp_path / "history.csv"

    PulseHistory(path).append("Sub01", 400, X, 42.5, True)
    # A brand new PulseHistory pointed at the same file should see it.
    records = PulseHistory(path).load_all()

    assert len(records) == 1
    assert records[0]["subject_id"] == "Sub01"


def test_multiple_subjects_and_taus_accumulate(tmp_path):
    history = PulseHistory(tmp_path / "history.csv")

    history.append("Sub01", 400, X, 40.0, True)
    history.append("Sub01", 600, X, 35.0, False)
    history.append("Sub02", 400, X, 44.0, True)

    records = history.load_all()
    subjects = {r["subject_id"] for r in records}
    taus = {r["tau_us"] for r in records}

    assert subjects == {"Sub01", "Sub02"}
    assert taus == {400.0, 600.0}


def test_load_for_subject_filters_by_subject(tmp_path):
    history = PulseHistory(tmp_path / "history.csv")
    history.append("Sub01", 400, X, 40.0, True)
    history.append("Sub02", 400, X, 44.0, True)

    records = history.load_for_subject("Sub01")
    assert [r["subject_id"] for r in records] == ["Sub01"]


def test_load_for_subject_and_axis_filters_by_axis(tmp_path):
    history = PulseHistory(tmp_path / "history.csv")
    history.append("Sub01", 400, X, 40.0, True)
    history.append("Sub01", 400, YZ, 30.0, False)
    history.append("Sub02", 400, X, 44.0, True)

    records = history.load_for_subject_and_axis("Sub01", [1, 0, 0])
    assert len(records) == 1
    assert records[0]["gradient_mT_m"] == 40.0


def test_missing_subject_id_is_stored_as_na(tmp_path):
    history = PulseHistory(tmp_path / "history.csv")
    history.append("", 400, X, 40.0, True)
    assert history.load_all()[0]["subject_id"] == "N/A"


def test_legacy_file_without_axis_is_migrated(tmp_path):
    path = tmp_path / "history.csv"
    path.write_text(
        "timestamp,subject_id,tau_us,gradient_mT_m,stimulated\n"
        "2026-01-01T10:00:00,Sub01,400,42.0,True\n",
        encoding="utf-8",
    )

    history = PulseHistory(path)
    assert path.read_text(encoding="utf-8").splitlines()[0].split(",") == FIELDNAMES

    records = history.load_all()
    assert len(records) == 1
    assert records[0]["gradient_axis"] is None
    # unknown axis -> excluded from axis-specific queries
    assert history.load_for_subject_and_axis("Sub01", X) == []


def test_shift_is_recorded_and_filtered(tmp_path):
    history = PulseHistory(tmp_path / "history.csv")
    history.append("Sub01", 400, X, 40.0, True)                  # default: no shift
    history.append("Sub01", 400, X, 50.0, True, shift_mm=20)
    history.append("Sub01", 400, X, 55.0, False, shift_mm=20.0)
    assert [r["shift_mm"] for r in history.load_all()] == [0.0, 20.0, 20.0]
    assert [r["gradient_mT_m"] for r in history.load_for_subject_and_axis("Sub01", X, shift_mm=20)] \
        == [50.0, 55.0]
    assert [r["gradient_mT_m"] for r in history.load_for_subject_and_axis("Sub01", X, shift_mm=0)] \
        == [40.0]
    assert len(history.load_for_subject_and_axis("Sub01", X)) == 3   # no shift filter


def test_file_without_shift_is_migrated(tmp_path):
    path = tmp_path / "history.csv"
    path.write_text(
        "timestamp,subject_id,tau_us,gradient_axis,gradient_mT_m,stimulated\n"
        '2026-01-01T10:00:00,Sub01,400,"[1.0, 0.0, 0.0]",42.0,True\n'
        "2026-01-01T10:01:00,Sub01,400,42.0,False\n",                  # 5-column row
        encoding="utf-8",
    )
    history = PulseHistory(path)
    assert path.read_text(encoding="utf-8").splitlines()[0].split(",") == FIELDNAMES
    records = history.load_all()
    assert [r["shift_mm"] for r in records] == [0.0, 0.0]
    assert [r["gradient_mT_m"] for r in history.load_for_subject_and_axis("Sub01", X, shift_mm=0)] \
        == [42.0]

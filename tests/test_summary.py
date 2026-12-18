"""Tests for pns_interface.core.summary."""

from pns_interface.core.acquisition import AcquisitionController
from pns_interface.core.summary import build_summary_text, save_summary

AXIS = [1.0, 0.0, 0.0]


def _make_controller_with_some_pulses():
    controller = AcquisitionController()
    controller.start(max_pulses=8, precision_percent=0.0001, gradient_axis=AXIS)

    responses = [True, False, False, True, True, False]
    for stimulated in responses:
        gradient = controller.propose_next_gradient()
        controller.record_response(stimulated, tau_us=400)

    return controller


def test_build_summary_contains_key_fields():
    controller = _make_controller_with_some_pulses()

    text = build_summary_text(
        subject_id="Subject42",
        tau_us=400,
        gradient_axis=AXIS,
        max_pulses=8,
        precision_percent=2.0,
        controller=controller,
    )

    assert "Subject42" in text
    assert "Gradient axis: [1.0, 0.0, 0.0]" in text
    assert "400" in text
    assert f"Pulses completed: {controller.current_pulse}" in text
    assert "Pulse-by-pulse detail" in text
    assert "Threshold estimate SD" in text
    assert "Threshold SD" in text  # per-pulse table column header


def test_build_summary_lists_every_pulse():
    controller = _make_controller_with_some_pulses()

    text = build_summary_text(
        subject_id="Subject42",
        tau_us=400,
        gradient_axis=AXIS,
        max_pulses=8,
        precision_percent=2.0,
        controller=controller,
    )

    lines_of_data = [
        line for line in text.splitlines()
        if line.strip() and line.strip()[0].isdigit()
    ]
    assert len(lines_of_data) == controller.current_pulse


def test_save_summary_writes_readable_file(tmp_path):
    controller = _make_controller_with_some_pulses()
    output_path = tmp_path / "summary.txt"

    save_summary(
        output_path,
        subject_id="Subject42",
        tau_us=400,
        gradient_axis=AXIS,
        max_pulses=8,
        precision_percent=2.0,
        controller=controller,
    )

    assert output_path.exists()
    content = output_path.read_text(encoding="utf-8")
    assert "Subject42" in content


def test_history_section_omitted_by_default():
    controller = _make_controller_with_some_pulses()

    text = build_summary_text(
        subject_id="Subject42", tau_us=400, gradient_axis=AXIS, max_pulses=8,
        precision_percent=2.0, controller=controller,
    )

    assert "All-time data" not in text


def test_history_section_included_when_requested():
    controller = _make_controller_with_some_pulses()

    history_records = [
        {"timestamp": "2026-01-01T10:00:00", "subject_id": "Sub01",
         "tau_us": 400.0, "gradient_axis": [1.0, 0.0, 0.0],
         "gradient_mT_m": 42.0, "stimulated": True},
        {"timestamp": "2026-01-02T10:00:00", "subject_id": "Sub02",
         "tau_us": 600.0, "gradient_axis": [0.0, 1.0, 1.0],
         "gradient_mT_m": 38.0, "stimulated": False},
    ]

    text = build_summary_text(
        subject_id="Subject42", tau_us=400, gradient_axis=AXIS, max_pulses=8,
        precision_percent=2.0, controller=controller,
        history_records=history_records,
    )

    assert "All-time data: all subjects, all axes, all rise times" in text
    assert "Gradient axis: [1.0, 0.0, 0.0]" in text
    assert "Gradient axis: [0.0, 1.0, 1.0]" in text
    assert "Sub01" in text
    assert "Sub02" in text
    assert "600" in text  # the other subject's rise time also appears


def test_history_section_handles_empty_history():
    controller = _make_controller_with_some_pulses()

    text = build_summary_text(
        subject_id="Subject42", tau_us=400, gradient_axis=AXIS, max_pulses=8,
        precision_percent=2.0, controller=controller,
        history_records=[],
    )

    assert "No historical data recorded yet" in text

def test_summary_shows_shift_when_given():
    controller = _make_controller_with_some_pulses()
    kwargs = dict(subject_id="S", tau_us=400, gradient_axis=AXIS, max_pulses=8,
                  precision_percent=2.0, controller=controller)
    assert "Shift: 20 mm" in build_summary_text(shift_mm=20.0, **kwargs)
    assert "Shift: -2.5 mm" in build_summary_text(shift_mm=-2.5, **kwargs)
    assert "Shift:" not in build_summary_text(**kwargs)


def _controller_with(responses, gradients):
    controller = AcquisitionController()
    controller.start(max_pulses=10, precision_percent=2, tau_us=400, gradient_axis=AXIS)
    for g, s in zip(gradients, responses):
        controller._deliver(g)
        controller.record_response(s, tau_us=400)
    return controller


def test_all_negative_threshold_is_undetermined():
    c = _controller_with([False] * 4, [20, 40, 60, 80])
    text = build_summary_text("S", 400, AXIS, 10, 2.0, c)
    line = next(l for l in text.splitlines() if l.startswith("Final estimated threshold"))
    assert "UNDETERMINED" in line and "no stimulation up to 80.0 mT/m" in line
    assert f"{c.model.threshold:.2f}" not in line                          # midpoint not reported
    assert "Final estimated slope: n/a" in text
    assert "Note: the threshold is UNDETERMINED" in text
    rows = [l for l in text.splitlines() if l.strip()[:1].isdigit() and "No" in l]
    assert rows and all("undetermined" in l for l in rows)
    assert c.threshold_text().startswith("UNDETERMINED")


def test_all_positive_threshold_is_undetermined():
    c = _controller_with([True] * 3, [50, 60, 70])
    assert "stimulation at every pulse" in c.threshold_text()


def test_mixed_responses_threshold_is_numeric():
    c = _controller_with([False, False, True, False, True], [20, 40, 60, 50, 55])
    text = build_summary_text("S", 400, AXIS, 10, 2.0, c)
    assert f"Final estimated threshold: {c.model.threshold:.2f} mT/m" in text
    assert "UNDETERMINED" not in text
    # running estimates: undetermined before the first stimulation, numeric after
    rows = [l.split() for l in text.splitlines() if l.strip()[:1].isdigit() and len(l.split()) >= 6]
    assert rows[0][4] == "undetermined" and rows[2][4] != "undetermined"

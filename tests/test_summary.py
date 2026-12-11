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

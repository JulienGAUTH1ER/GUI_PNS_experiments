"""Tests for core/pulseq_export.py: one single, always-overwritten .seq file."""

import sys
import types

import pytest

from pns_interface.core import pulseq_export as export
from pns_interface.core.pulseq_export import (
    PULSEQ_FILE_NAME,
    PulseqExportError,
    remove_pns_sequence,
    save_pns_sequence,
)


class _FakeSeq:
    """Stand-in for pypulseq.Sequence: only what save_pns_sequence uses."""

    def __init__(self, tag):
        self.tag = tag
        self.definitions = {}

    def set_definition(self, key, value):
        self.definitions[key] = value

    def write(self, path):
        with open(path, "w") as f:
            f.write(f"{self.tag} {self.definitions}")


@pytest.fixture
def fake_build(monkeypatch):
    """Avoid the pypulseq dependency: the builder returns a fake sequence."""
    monkeypatch.setattr(
        export, "build_pns_test_sequence",
        lambda g, tau, axis, **kw: _FakeSeq(f"g={g} tau={tau}"),
    )


def test_file_name_is_fixed():
    assert PULSEQ_FILE_NAME == "pns_pulse.seq"


def test_each_save_overwrites_the_same_file(tmp_path, fake_build):
    first = save_pns_sequence(tmp_path, 1, 10.0, 120, "x")
    second = save_pns_sequence(tmp_path, 2, 25.0, 300, [0, 1, 1])

    assert first == second == tmp_path / PULSEQ_FILE_NAME
    assert [f.name for f in tmp_path.iterdir()] == [PULSEQ_FILE_NAME]  # no temp file left
    text = second.read_text()
    assert "g=25.0" in text and "tau=300" in text and "g=10.0" not in text
    assert "'PulseIndex': 2" in text


def test_creates_missing_folder(tmp_path, fake_build):
    target = tmp_path / "a" / "b"
    path = save_pns_sequence(target, 1, 10.0, 120, "x")
    assert path.exists()


def test_failed_export_keeps_previous_file(tmp_path, monkeypatch, fake_build):
    save_pns_sequence(tmp_path, 1, 10.0, 120, "x")
    before = (tmp_path / PULSEQ_FILE_NAME).read_text()

    def boom(self, path):
        with open(path, "w") as f:
            f.write("partial")
        raise OSError("disk full")

    monkeypatch.setattr(_FakeSeq, "write", boom)
    with pytest.raises(PulseqExportError):
        save_pns_sequence(tmp_path, 2, 20.0, 120, "x")

    assert (tmp_path / PULSEQ_FILE_NAME).read_text() == before
    assert [f.name for f in tmp_path.iterdir()] == [PULSEQ_FILE_NAME]


def test_no_folder_raises():
    with pytest.raises(PulseqExportError):
        save_pns_sequence(None, 1, 10.0, 120, "x")


def test_remove_pns_sequence(tmp_path, fake_build):
    save_pns_sequence(tmp_path, 1, 10.0, 120, "x")
    remove_pns_sequence(tmp_path)
    assert list(tmp_path.iterdir()) == []
    remove_pns_sequence(tmp_path)   # already gone: no error
    remove_pns_sequence(None)       # no folder: no error


def test_legacy_label_helpers_are_gone():
    # file name no longer encodes tau / axis
    assert not hasattr(export, "_format_tau_label")
    assert not hasattr(export, "_format_axis_label")

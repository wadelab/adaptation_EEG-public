#!/usr/bin/env python3
"""Shared phase parsing/label helpers for exp4 luminance EEG."""

from __future__ import annotations


VALID_PHASES = ("pre_probe", "adapt", "post_probe")
PHASE_LABELS = {
    "pre_probe": "Pre-adapt probe",
    "adapt": "Adaptation",
    "post_probe": "Post-adapt probe",
}


def parse_phases_arg(raw: str) -> list[str]:
    phases = [part.strip() for part in raw.split(",") if part.strip()]
    if not phases:
        raise ValueError("At least one phase must be specified")
    invalid = [phase for phase in phases if phase not in VALID_PHASES]
    if invalid:
        raise ValueError(f"Invalid phase(s): {', '.join(invalid)}")
    return phases


def phase_label(phase: str) -> str:
    return PHASE_LABELS.get(phase, phase)


def phase_list_label(phases: list[str]) -> str:
    return " + ".join(phase_label(phase) for phase in phases)

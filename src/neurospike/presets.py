"""Declarative preset table for neurospike cortical BCI scenarios."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PresetSpec:
    """Declarative specification for one neurospike preset."""

    preset_id: str
    title: str
    subtitle: str
    badge: str
    accent_rgb: tuple[int, int, int]
    stimulus: str  # reach | cursor | stdp | gamma | replay | v1
    topology: str  # local | torus | orientation | sequence
    tuning: str  # direction | orientation | none
    decode_mode: str  # velocity | position
    seed: int = 7
    duration_ms: float = 1200.0
    inh_fraction: float = 0.2
    ei_balance: float = 1.0
    noise: float = 3.0
    drive_exc: float = 4.0
    drive_inh: float = 2.0
    stim_amp: float = 10.0
    stim_period_ms: float = 600.0
    tuning_sharpness: float = 2.0
    cursor_path: str = "circle"
    assoc_lag_ms: float = 10.0
    ripple_event_ms: float = 120.0
    stim_orientation: float = 0.0
    exc_sigma: float = 0.12
    inh_sigma: float = 0.08
    exc_out: int = 60
    inh_out: int = 50
    w_exc: float = 0.05
    w_inh: float = 0.3
    inh_to_exc_only: bool = False
    delay_per_unit_ms: float = 6.0
    bg_rate_hz: float = 400.0
    bg_weight: float = 0.25
    tau_exc_ms: float = 5.0
    tau_inh_ms: float = 6.0
    stdp_lr: float = 0.0
    stdp_depression: float = 1.05
    decode_window_ms: float = 60.0
    decode_speed: float = 1.0


PRESETS: dict[str, PresetSpec] = {
    "motor-cortex": PresetSpec(
        preset_id="motor-cortex",
        title="Motor Cortex Tuning",
        subtitle="M1 direction-tuned population vector | center-out reaches",
        badge="POPULATION VECTOR",
        accent_rgb=(80, 230, 255),
        stimulus="reach",
        topology="local",
        tuning="direction",
        decode_mode="velocity",
        stim_period_ms=1200.0,
        stim_amp=12.0,
        decode_speed=13.0,
    ),
    "bci-cursor-decode": PresetSpec(
        preset_id="bci-cursor-decode",
        title="BCI Cursor Decode",
        subtitle="1024-channel implant | closed-loop 2D cursor decode + MSE",
        badge="CLOSED-LOOP BCI",
        accent_rgb=(255, 90, 220),
        stimulus="cursor",
        topology="local",
        tuning="direction",
        decode_mode="velocity",
        stim_period_ms=900.0,
        stim_amp=12.0,
        cursor_path="figure8",
        decode_speed=3.0,
    ),
    "stdp-associative": PresetSpec(
        preset_id="stdp-associative",
        title="STDP Associative",
        subtitle="Causal A->B pairing | spike-timing plasticity binds assemblies",
        badge="PLASTICITY",
        accent_rgb=(255, 200, 80),
        stimulus="stdp",
        topology="local",
        tuning="none",
        decode_mode="position",
        stim_period_ms=90.0,
        stim_amp=22.0,
        stdp_lr=0.004,
        duration_ms=1500.0,
    ),
    "gamma-oscillation": PresetSpec(
        preset_id="gamma-oscillation",
        title="Gamma Oscillation",
        subtitle="PING excitatory-inhibitory loop | 40 Hz synchrony",
        badge="PING 40 Hz",
        accent_rgb=(140, 255, 160),
        stimulus="gamma",
        topology="local",
        tuning="none",
        decode_mode="position",
        stim_amp=16.0,
        bg_rate_hz=20.0,
        noise=1.5,
        w_inh=0.4,
    ),
    "hippocampal-replay": PresetSpec(
        preset_id="hippocampal-replay",
        title="Hippocampal Replay",
        subtitle="Sharp-wave ripple | sequential place-cell sweep",
        badge="SWR REPLAY",
        accent_rgb=(190, 140, 255),
        stimulus="replay",
        topology="sequence",
        tuning="none",
        decode_mode="position",
        stim_period_ms=400.0,
        ripple_event_ms=110.0,
        stim_amp=36.0,
        bg_rate_hz=150.0,
    ),
    "visual-v1": PresetSpec(
        preset_id="visual-v1",
        title="Visual V1 Waves",
        subtitle="Oriented drifting bar | retinotopic traveling activation",
        badge="RETINOTOPY",
        accent_rgb=(255, 140, 110),
        stimulus="v1",
        topology="orientation",
        tuning="orientation",
        decode_mode="position",
        stim_orientation=0.0,
        stim_amp=36.0,
        bg_rate_hz=150.0,
    ),
}

PRESET_ORDER: tuple[str, ...] = tuple(PRESETS.keys())


def get_preset(preset_id: str) -> PresetSpec:
    """Look up a preset by id, raising a helpful error for unknown ids."""
    try:
        return PRESETS[preset_id]
    except KeyError as exc:
        raise KeyError(
            f"unknown preset {preset_id!r}; choose from {', '.join(PRESET_ORDER)}"
        ) from exc


def list_presets() -> list[PresetSpec]:
    """Return all presets in canonical display order."""
    return [PRESETS[p] for p in PRESET_ORDER]

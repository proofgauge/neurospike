"""neurospike: spiking neural network & cortical BCI array simulator."""

from neurospike.presets import (
    PRESET_ORDER,
    PRESETS,
    PresetSpec,
    get_preset,
    list_presets,
)
from neurospike.solver import SimOverrides, SimResult, simulate, telemetry

__version__ = "1.0.0"

__all__ = [
    "PRESETS",
    "PRESET_ORDER",
    "PresetSpec",
    "SimOverrides",
    "SimResult",
    "__version__",
    "get_preset",
    "list_presets",
    "simulate",
    "telemetry",
]

"""The long-running research loop: parallel search, checkpointing, accumulation."""

from data.panels_io import latest_snapshot, load_context

from .doctor import DoctorCheck, Readiness, doctor_exit_code, format_report, run_checks
from .runner import (
    CheckpointError,
    FactorModeError,
    LoopConfig,
    LoopState,
    library_seed,
    load_checkpoint,
    load_checkpoint_cache,
    run_loop,
    save_checkpoint,
)

__all__ = [
    "DoctorCheck",
    "Readiness",
    "LoopConfig",
    "LoopState",
    "CheckpointError",
    "FactorModeError",
    "latest_snapshot",
    "library_seed",
    "load_checkpoint",
    "load_checkpoint_cache",
    "load_context",
    "doctor_exit_code",
    "format_report",
    "run_checks",
    "run_loop",
    "save_checkpoint",
]

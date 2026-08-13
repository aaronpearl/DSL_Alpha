"""The long-running research loop: parallel search, checkpointing, accumulation."""

from data.panels_io import latest_snapshot, load_context

from .runner import LoopConfig, LoopState, library_seed, load_checkpoint, run_loop, save_checkpoint

__all__ = [
    "LoopConfig",
    "LoopState",
    "latest_snapshot",
    "library_seed",
    "load_checkpoint",
    "load_context",
    "run_loop",
    "save_checkpoint",
]

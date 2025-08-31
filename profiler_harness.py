# profiler_harness.py
"""
Chrome-trace profiler harness for short bursts of training.
Two ways to use:
  1) Context manager: wrap your training loop and call .step() each iteration.
  2) Closed-form runner: pass a `step_fn(i)` closure that performs one train step.

Writes a Chrome trace JSON you can open in chrome://tracing
"""

from __future__ import annotations
from typing import Optional, Callable
from pathlib import Path

class ProfileNextSteps:
    def __init__(self, out_path: str, wait: int = 5, warmup: int = 5, active: int = 30, with_stacks: bool = True):
        import torch
        self.out_path = Path(out_path)
        self.wait, self.warmup, self.active = wait, warmup, active
        activities = [torch.profiler.ProfilerActivity.CPU]
        if torch.cuda.is_available():
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        self.prof = torch.profiler.profile(
            activities=activities,
            schedule=torch.profiler.schedule(wait=wait, warmup=warmup, active=active, repeat=1),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(str(self.out_path.parent)),
            record_shapes=True,
            with_stack=with_stacks,
            profile_memory=True,
            with_flops=True,
        )
        self._step = 0
        self.out_path = self.out_path  # directory for TB traces

    def __enter__(self):
        self.prof.__enter__()
        return self

    def step(self):
        self.prof.step()
        self._step += 1

    def __exit__(self, exc_type, exc, tb):
        self.prof.__exit__(exc_type, exc, tb)

def profile_training(out_dir: str, steps: int, step_fn: Callable[[int], None], wait: int = 5, warmup: int = 5):
    """
    Run `step_fn(i)` for `steps` steps while capturing a Chrome trace under `out_dir`.
    """
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    with ProfileNextSteps(out / "trace", wait=wait, warmup=warmup, active=max(steps - wait - warmup, 1)) as prof:
        for i in range(steps):
            step_fn(i)
            prof.step()

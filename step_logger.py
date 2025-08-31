# step_logger.py
"""
CSV step logger with a rich schema suitable for agent diagnostics.
Usage:
    logger = StepLogger(csv_path=args.step_csv, world_size=getattr(args, "world_size", 1))
    ...
    logger.log(step=step, epoch=epoch, batch_idx=i, loss=loss.item(), lr=lr,
               dt_data=dt_data, dt_compute=dt_compute, step_time=dt_step,
               tokens=tokens_this_batch, seqs=seqs_this_batch,
               grad_norm=grad_norm, gpu_mem_alloc=gpu_mem_alloc, notes=None)
"""

from __future__ import annotations
import csv, os, time, math, json, io
from pathlib import Path
from typing import Optional, Dict, Any

def _try_psutil_mem() -> dict:
    try:
        import psutil, os
        p = psutil.Process(os.getpid())
        mem = p.memory_info()
        return {
            "cpu_mem_MB": round(mem.rss / (1024**2), 2),
            "cpu_mem_vms_MB": round(mem.vms / (1024**2), 2),
        }
    except Exception:
        return {}

def _try_gpu_mem() -> dict:
    try:
        import torch
        if torch.cuda.is_available():
            alloc = torch.cuda.memory_allocated() / (1024**3)
            reserved = torch.cuda.memory_reserved() / (1024**3)
            return {"gpu_mem_alloc_GB": round(alloc, 3), "gpu_mem_reserved_GB": round(reserved, 3)}
    except Exception:
        pass
    return {}

class StepLogger:
    DEFAULT_FIELDS = [
        "ts", "step", "epoch", "batch_idx",
        "loss", "loss_smooth",
        "lr",
        "dt_data", "dt_compute", "step_time",
        "seqs", "tokens", "seqs_per_s", "tokens_per_s",
        "grad_norm", "clip_events",
        "gpu_util_pct", "gpu_mem_alloc_GB", "gpu_mem_reserved_GB",
        "cpu_mem_MB",
        "amp_enabled", "nan_inf_flag", "overflow_events",
        "notes"
    ]
    def __init__(self, csv_path: str, world_size: int = 1, smooth: float = 0.98):
        self.path = Path(csv_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.world_size = max(1, int(world_size))
        self.smooth = smooth
        self._last_smooth = None
        self._writer = None
        self._file = None
        self._header_written = False

    def _open(self):
        if self._file is None:
            self._file = self.path.open("a", newline="")
            self._writer = csv.DictWriter(self._file, fieldnames=self.DEFAULT_FIELDS, extrasaction="ignore")
            if self._file.tell() == 0:
                self._writer.writeheader()
                self._header_written = True

    def close(self):
        if self._file:
            self._file.flush()
            self._file.close()
            self._file = None

    def log(self,
            step: int, epoch: int, batch_idx: int,
            loss: Optional[float] = None, lr: Optional[float] = None,
            dt_data: Optional[float] = None, dt_compute: Optional[float] = None, step_time: Optional[float] = None,
            seqs: Optional[int] = None, tokens: Optional[int] = None,
            grad_norm: Optional[float] = None, clip_events: Optional[int] = None,
            gpu_util_pct: Optional[float] = None, amp_enabled: Optional[bool] = None,
            nan_inf_flag: Optional[bool] = None, overflow_events: Optional[int] = None,
            notes: Optional[str] = None):
        self._open()
        row = {
            "ts": time.time(),
            "step": step, "epoch": epoch, "batch_idx": batch_idx,
            "loss": loss,
            "lr": lr,
            "dt_data": dt_data, "dt_compute": dt_compute, "step_time": step_time,
            "seqs": seqs, "tokens": tokens,
            "grad_norm": grad_norm, "clip_events": clip_events,
            "gpu_util_pct": gpu_util_pct, "amp_enabled": amp_enabled,
            "nan_inf_flag": nan_inf_flag, "overflow_events": overflow_events,
            "notes": notes
        }

        # Throughput
        if step_time and tokens:
            row["tokens_per_s"] = tokens / step_time
        if step_time and seqs:
            row["seqs_per_s"] = seqs / step_time

        # Exponential moving average of loss
        if loss is not None:
            if self._last_smooth is None:
                self._last_smooth = loss
            else:
                self._last_smooth = self.smooth * self._last_smooth + (1.0 - self.smooth) * loss
            row["loss_smooth"] = self._last_smooth

        # Memory
        row.update(_try_psutil_mem())
        row.update(_try_gpu_mem())

        self._writer.writerow(row)
        # keep file flushed for tail -f
        try:
            self._file.flush()
        except Exception:
            pass

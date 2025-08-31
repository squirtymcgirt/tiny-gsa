# run_manifest.py
"""
Minimal run manifest + registry helper for AI-operable training.
Drop this file into your project and import:
    from run_manifest import start_run, finalize_run, append_registry
"""

from __future__ import annotations
import os, json, time, hashlib, platform, subprocess, uuid
from pathlib import Path
from typing import Any, Dict, Optional

def _safe(cmd: list[str]) -> Optional[str]:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True, timeout=3)
        return out.strip()
    except Exception:
        return None

def _sha256_file(path: str) -> Optional[str]:
    try:
        import hashlib
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(1024*1024), b''):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None

def collect_env() -> Dict[str, Any]:
    env = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    try:
        import torch
        env.update({
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_version": getattr(torch.version, "cuda", None),
            "cudnn_version": getattr(torch.backends.cudnn, "version", lambda: None)(),
        })
        if torch.cuda.is_available():
            env["gpu_name"] = torch.cuda.get_device_name(0)
            env["gpu_count"] = torch.cuda.device_count()
            env["compute_capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
            try:
                env["gpu_mem_total_GB"] = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
            except Exception:
                pass
    except Exception:
        pass

    # nvidia-smi summary (best-effort)
    smi = _safe(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    if smi: env["nvidia_smi_summary"] = smi

    # git info (best-effort)
    git = {
        "commit": _safe(["git", "rev-parse", "HEAD"]),
        "branch": _safe(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "status_short": _safe(["git", "status", "--porcelain"]),
        "remote": _safe(["git", "remote", "-v"]),
    }
    env["git"] = git
    return env

def _default_run_id() -> str:
    ts = time.strftime("%Y%m%d-%H%M%S")
    rand = uuid.uuid4().hex[:6]
    return f"run-{ts}-{rand}"

def start_run(base_dir: str | Path,
              args: Optional[dict] = None,
              resolved_config: Optional[dict] = None,
              dataset_info: Optional[dict] = None,
              tokenizer_info: Optional[dict] = None,
              extra: Optional[dict] = None) -> dict:
    """
    Creates a run directory with a manifest.json that captures reproducibility info.
    Returns the manifest dict (which includes run_dir).

    base_dir: directory under which run/ subfolders are created (e.g., "checkpoints" or "runs").
    """
    base_dir = Path(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    run_id = (args.get("run_id") if isinstance(args, dict) else None) or _default_run_id()
    run_dir = base_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    env = collect_env()

    man = {
        "run_id": run_id,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "run_dir": str(run_dir),
        "env": env,
        "args": args or {},
        "resolved_config": resolved_config or {},
        "dataset": dataset_info or {},
        "tokenizer": tokenizer_info or {},
        "extra": extra or {},
        "artifacts": {},
        "events": [],
        "best": {}
    }
    (run_dir / "manifest.json").write_text(json.dumps(man, indent=2))
    return man

def update_manifest(manifest: dict, **patch) -> dict:
    manifest.update(patch)
    run_dir = Path(manifest["run_dir"])
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest

def log_event(manifest: dict, kind: str, payload: dict):
    evt = {"t": time.time(), "kind": kind, "payload": payload}
    manifest.setdefault("events", []).append(evt)
    update_manifest(manifest)

def record_artifact(manifest: dict, name: str, path: str):
    p = Path(path)
    manifest.setdefault("artifacts", {})[name] = {
        "path": str(p),
        "exists": p.exists(),
        "sha256": _sha256_file(str(p)) if p.exists() and p.is_file() else None
    }
    update_manifest(manifest)

def record_best(manifest: dict, metric_name: str, metric_value: float, ckpt_path: Optional[str] = None):
    manifest["best"] = {
        "metric": metric_name,
        "value": metric_value,
        "ckpt": ckpt_path
    }
    update_manifest(manifest)

def finalize_run(manifest: dict, status: str = "success", note: Optional[str] = None):
    manifest["status"] = status
    if note:
        manifest.setdefault("notes", []).append(note)
    update_manifest(manifest)

def append_registry(registry_path: str | Path, manifest: dict):
    """
    Appends a one-line JSON object to a registry file (JSONL). Creates if missing.
    """
    rp = Path(registry_path); rp.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({
        "run_id": manifest.get("run_id"),
        "created_at": manifest.get("created_at"),
        "best": manifest.get("best", {}),
        "manifest_path": str(Path(manifest["run_dir"]) / "manifest.json"),
        "log_csv": manifest.get("artifacts", {}).get("step_csv", {}).get("path"),
        "trace": manifest.get("artifacts", {}).get("chrome_trace", {}).get("path"),
        "notes": manifest.get("notes", []),
    })
    with open(rp, "a") as f:
        f.write(line + "\n")

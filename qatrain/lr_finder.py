
from dataclasses import dataclass
from typing import Optional
import numpy as np, math, torch, os, copy
from .amp_utils import make_scaler, autocast_ctx, get_device

def _set_lr(optimizer, lr: float):
    for pg in optimizer.param_groups:
        pg["lr"] = lr

@dataclass
class LRFindResult:
    lrs: list
    losses: list
    smooth: list
    suggested: float
    lr_min_loss: float
    lr_steepest: float
    diverged_at: Optional[int]

def _lr_plot(lrs, losses, smooth, suggested, path_png):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig = plt.figure(); ax = fig.add_subplot(111)
    ax.set_xscale("log")
    ax.plot(lrs, smooth, label="smoothed")
    ax.plot(lrs, losses, alpha=0.35, label="raw")
    if suggested: ax.axvline(suggested, ls="--", label=f"suggested={suggested:.3g}")
    ax.set_xlabel("learning rate (log)"); ax.set_ylabel("loss")
    ax.grid(True, which="both"); ax.legend(); fig.tight_layout()
    fig.savefig(path_png, dpi=160); plt.close(fig)

def run_lr_finder_inplace(
    model, optimizer, loss_fn, train_loader,
    *, steps=600, start_lr=1e-6, end_lr=1e-1,
    clip_grad=1.0, smooth_beta=0.98, diverge_thres=4.0,
    amp_enabled=True, amp_dtype="fp16", device=None,
    csv_path="checkpoints/lr_find.csv", png_path="checkpoints/lr_find.png",
):
    dev = device or get_device()
    scaler = make_scaler(enabled=(amp_enabled and amp_dtype == "fp16" and torch.cuda.is_available()))
    # Snapshot state to restore
    model_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
    opt_state = copy.deepcopy(optimizer.state_dict())

    gamma = (end_lr / start_lr) ** (1.0 / max(steps - 1, 1))
    lr = start_lr; _set_lr(optimizer, lr)

    best = float("inf"); ema, ema_bc = None, 1.0
    lrs, losses, smooth = [], [], []
    diverged_at = None

    writer = None; f_csv = None
    if csv_path:
        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
        import csv as _csv
        f_csv = open(csv_path, "w", newline="")
        writer = _csv.writer(f_csv); writer.writerow(["step","lr","loss","loss_smooth"])

    model.train(); it = iter(train_loader)
    for step in range(steps):
        try: batch = next(it)
        except StopIteration:
            it = iter(train_loader); batch = next(it)
        if isinstance(batch, (list, tuple)) and len(batch) == 2:
            x, y = batch
        elif isinstance(batch, dict) and "x" in batch and "y" in batch:
            x, y = batch["x"], batch["y"]
        else:
            x, y = batch
        x, y = x.to(dev), y.to(dev)
        optimizer.zero_grad(set_to_none=True)

        use_amp = amp_enabled and torch.cuda.is_available()
        if use_amp:
            with autocast_ctx(enabled=True):
                logits = model(x); loss = loss_fn(logits, y)
            scaler.scale(loss).backward()
            if clip_grad and clip_grad > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            scaler.step(optimizer); scaler.update()
        else:
            logits = model(x); loss = loss_fn(logits, y)
            loss.backward()
            if clip_grad and clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            optimizer.step()

        raw = float(loss.detach().cpu())
        ema = raw if ema is None else smooth_beta*ema + (1 - smooth_beta)*raw
        ema_bc *= smooth_beta; sm = ema / (1 - ema_bc + 1e-12)

        lrs.append(lr); losses.append(raw); smooth.append(sm)
        if writer: writer.writerow([step+1, lr, raw, sm])

        if (not math.isfinite(sm)) or sm > diverge_thres * best:
            diverged_at = step + 1; break
        best = min(best, sm)

        lr *= gamma; _set_lr(optimizer, lr)

    if f_csv: f_csv.close()

    log_lrs = np.log10(np.array(lrs))
    smooth_np = np.array(smooth)
    slope = np.gradient(smooth_np, log_lrs)
    i_min = int(np.argmin(smooth_np)); lr_min_loss = float(lrs[i_min])
    i_steep = int(np.argmin(slope));   lr_steepest = float(lrs[i_steep])
    warm = max(10, len(lrs)//20)
    i_turn = next((i for i in range(warm, len(lrs)) if slope[i] >= 0.0), None)
    suggested = (float(lrs[i_turn-1])*0.5) if (i_turn and i_turn>0) else lr_min_loss*0.5

    _lr_plot(lrs, losses, smooth, suggested, png_path)

    # Restore state
    model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(opt_state)
    try: torch.cuda.empty_cache()
    except Exception: pass

    return LRFindResult(lrs, losses, smooth, suggested, lr_min_loss, lr_steepest, diverged_at)

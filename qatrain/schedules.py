
import math, torch

def linear_warmup_cosine(step, warmup, total_steps, base_lr):
    if step < warmup:
        return base_lr * step / max(1, warmup)
    t = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return 0.5 * base_lr * (1 + math.cos(math.pi * t))

class LRCosine:
    def __init__(self, base_lr: float, warmup_steps: int, total_steps: int, lr_min: float):
        self.base_lr = base_lr
        self.warm = warmup_steps
        self.total = total_steps
        self.lr_min = lr_min
    def __call__(self, step_idx: int) -> float:
        if step_idx < self.warm:
            return self.base_lr * (step_idx / max(1, self.warm))
        t = min(1.0, (step_idx - self.warm) / max(1, self.total - self.warm))
        return self.lr_min + 0.5 * (self.base_lr - self.lr_min) * (1 + math.cos(math.pi * t))

class LRConstant:
    def __init__(self, base_lr: float, warmup_steps: int):
        self.base_lr = base_lr; self.warm = warmup_steps
    def __call__(self, step_idx: int) -> float:
        if step_idx < self.warm:
            return self.base_lr * (step_idx / max(1, self.warm))
        return self.base_lr

def make_onecycle(opt, max_lr, total_steps, pct_start=0.1, div_factor=25.0, final_div_factor=1e4):
    for pg in opt.param_groups:
        pg['lr'] = max(max_lr/div_factor, 1e-8)
    return torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=max_lr, total_steps=total_steps,
        pct_start=pct_start, anneal_strategy='cos',
        div_factor=div_factor, final_div_factor=final_div_factor
    )

def export_schedule_csv(path, *, total_steps, lr_fn=None, onecycle=None):
    """Write step,lr for analysis/agents."""
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["step","lr"])
        for s in range(total_steps):
            if onecycle is not None:
                # OneCycle doesn't expose a pure function; approximate from optimizer state after stepping.
                # Agents still get a faithful lr after each scheduler.step() during dry-plan.
                pass
            lr = lr_fn(s) if lr_fn is not None else None
            w.writerow([s, lr])
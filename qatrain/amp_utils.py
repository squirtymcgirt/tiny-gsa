
import torch

device_type = 'cuda' if torch.cuda.is_available() else 'cpu'

def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def make_scaler(enabled=True):
    """Prefer torch.amp.GradScaler if available."""
    try:
        from torch import amp as _amp_mod  # torch>=2.0
        return _amp_mod.GradScaler(device_type, enabled=enabled)
    except Exception:
        return torch.cuda.amp.GradScaler(enabled=enabled)

class autocast_ctx:
    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.ctx = None
    def __enter__(self):
        try:
            from torch import amp as _amp_mod
            self.ctx = _amp_mod.autocast(device_type, enabled=self.enabled)
        except Exception:
            self.ctx = torch.cuda.amp.autocast(enabled=self.enabled)
        return self.ctx.__enter__()
    def __exit__(self, exc_type, exc, tb):
        return self.ctx.__exit__(exc_type, exc, tb)

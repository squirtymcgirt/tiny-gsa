
import os, csv, random, torch

def set_seed(seed=0):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def init_csv(path, fieldnames, fresh=False):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new_file = fresh or (not os.path.exists(path))
    f = open(path, "w" if fresh else "a", newline="")
    w = csv.DictWriter(f, fieldnames=fieldnames)
    if new_file:
        w.writeheader()
    return f, w

def maybe_plot_csv(csv_path, png_path):
    if not png_path or not os.path.exists(csv_path):
        return
    try:
        import matplotlib.pyplot as plt
        import pandas as pd
    except Exception:
        print("[plot] matplotlib/pandas unavailable; skipping plot render")
        return
    try:
        df = pd.read_csv(csv_path)
        fig = plt.figure()
        if 'train_loss' in df.columns:
            df['train_loss'].plot(label='train_loss')
        if 'val_loss' in df.columns:
            df['val_loss'].plot(label='val_loss')
        plt.legend(); plt.xlabel('epoch'); plt.ylabel('loss'); plt.tight_layout()
        fig.savefig(png_path, dpi=140)
        plt.close(fig)
        print(f"[plot] wrote {png_path}")
    except Exception as e:
        print(f"[plot] skipped ({e})")

# train.py — refactored: YAML/template moved to configio.py; call-sites updated.

import argparse, os, sys, math, textwrap, torch
from pathlib import Path

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = True
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass

from torch import nn
from qatrain import (
    set_seed, get_device, load_tokenizer, HFTinyStoriesSubwordLM,
    make_scaler, autocast_ctx, linear_warmup_cosine, evaluate, train as train_loop,
    run_lr_finder_inplace, fuse_for_qat, build_qconfig, prepare_model_for_qat, maybe_plot_csv
)

# NEW: externalize YAML helpers
import configio
from run_manifest import start_run, record_artifact, record_best, finalize_run, append_registry, log_event

# Model import contract preserved
try:
    from models.textconv_gsa import TextConvGSA
except Exception as e:
    print("[fatal] cannot import models.textconv_gsa:", e, flush=True)
    raise


def build_parser():
    ap = argparse.ArgumentParser(description="TinyStories subword LM training with optional eager-mode QAT (refactored)")

    # Data
    ap.add_argument('--dataset', default='roneneldan/TinyStories', help='HF dataset name')
    ap.add_argument('--tokenizer', default='checkpoints/tokenizer.json', help='Path to HF tokenizers Tokenizer JSON')
    ap.add_argument('--seq_len', type=int, default=192)
    ap.add_argument('--cache_dir', default='cache')
    ap.add_argument('--streaming', action='store_true')
    ap.add_argument('--limit_train', type=int, default=None)
    ap.add_argument('--limit_val', type=int, default=2000)
    ap.add_argument('--val_steps', type=int, default=0,
                    help='if >0, evaluate on at most this many batches per epoch; 0=auto ~= 20% of steps_per_epoch')

    # Model
    ap.add_argument('--channels', type=int, default=64)
    ap.add_argument('--pdrop_embed', type=float, default=0.1)
    ap.add_argument('--pdrop_block', type=float, default=0.1)
    ap.add_argument('--pdrop_head', type=float, default=0.1)
    ap.add_argument('--drop_path', type=float, default=0.0)
    ap.add_argument('--export_graph', action='store_true', help='Exports FX graph of model')

    # Train
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--batch_size', type=int, default=256)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--weight_decay', type=float, default=0.0)
    ap.add_argument('--label_smoothing', type=float, default=0.0)

    # Schedule / early stop
    ap.add_argument('--warmup', type=int, default=1000)
    ap.add_argument('--total_steps', type=int, default=200000)
    ap.add_argument('--patience', type=int, default=10)
    # Epoch pacing
    ap.add_argument('--steps_per_epoch', type=int, default=0,
                    help='if >0, run at most this many steps per epoch; 0=auto ceil(total_steps/epochs)')
    # Checkpointing cadence
    ap.add_argument('--ckpt_every_epochs', type=int, default=2,
                    help='save a checkpoint every N epochs (in addition to best)')
    # Verbose logging
    ap.add_argument('--log_interval', type=int, default=100,
                    help='Steps between console logs during training (set 1 for max verbosity).')
    ap.add_argument('--step_csv', type=str, default=None,
                    help='Optional CSV path to record per-step logs.')

    # Run & profiling
    ap.add_argument('--run_base_dir', type=str, default='runs')
    ap.add_argument('--profile_steps', type=int, default=0)
    ap.add_argument('--profile_wait', type=int, default=5)
    ap.add_argument('--profile_warmup', type=int, default=5)
    ap.add_argument('--trace_dir', type=str, default=None)
    ap.add_argument('--controller_json', type=str, default=None,
                    help='Path to a JSON control file that can adjust knobs mid-run.')
    ap.add_argument('--plan_only', action='store_true', help='Emit schedule.csv and exit.')
    ap.add_argument('--dry_run', action='store_true', help='Load data, build model, do one fwd/bwd step, then exit.')
    ap.add_argument('--schedule_csv', type=str, default='schedule.csv')
    ap.add_argument('--eval_out', type=str, default=None, help='Where to append eval.jsonl')

    # QAT
    ap.add_argument('--qat', action='store_true', help='Enable eager-mode QAT')
    ap.add_argument('--qat_backend', default='qnnpack', choices=['qnnpack','fbgemm'])
    ap.add_argument('--dequantize_embeddings', action='store_true',
                    help='Set qconfig=None on embedding layers before prepare_qat')

    # I/O
    ap.add_argument('--save', default='checkpoints/textconv_gsa_bpe.pt')
    ap.add_argument('--save_int8', default=None, help='If set and --qat used, convert() and save quantized model here')
    ap.add_argument('--log_csv', default='checkpoints/train_log.csv')
    ap.add_argument('--fresh_log', action='store_true')
    ap.add_argument('--plot_png', type=str, default='checkpoints/train_log.png')

    # LR finder
    ap.add_argument('--lr_finder', action='store_true', help='Run LR range test, save CSV/PNG, then exit.')
    ap.add_argument('--lr_finder_steps', type=int, default=600)
    ap.add_argument('--lr_finder_start', type=float, default=1e-6)
    ap.add_argument('--lr_finder_end', type=float, default=1e-1)
    ap.add_argument('--lr_finder_clip', type=float, default=1.0)
    ap.add_argument('--lr_find_csv', type=str, default='checkpoints/lr_find.csv')
    ap.add_argument('--lr_find_png', type=str, default='checkpoints/lr_find.png')

    # Scheduling
    ap.add_argument('--sched', default='cosine', choices=['cosine','onecycle','constant'])
    ap.add_argument('--lr_min', type=float, default=None, help='If None, defaults to lr/75 for cosine')
    ap.add_argument('--warmup_pct', type=float, default=None,
                    help='Fraction of total_steps for warmup (overrides --warmup if set)')
    # OneCycle extras
    ap.add_argument('--pct_start', type=float, default=0.1)
    ap.add_argument('--div_factor', type=float, default=25.0)
    ap.add_argument('--final_div_factor', type=float, default=1e4)
    # Optimizer hygiene
    ap.add_argument('--grad_accum', type=int, default=1)
    ap.add_argument('--clip_grad', type=float, default=1.0)
    ap.add_argument('--adam_eps', type=float, default=1e-8)
    ap.add_argument('--betas', type=str, default='0.9,0.95')  # parse to tuple

    # QAT controls
    ap.add_argument('--qgranularity', default='per_channel', choices=['per_channel','per_tensor'],
                    help='Weight quant granularity')
    ap.add_argument('--qobserver', default='moving_avg', choices=['moving_avg','minmax'],
                    help='Activation observer type')
    ap.add_argument('--obs_disable_after', type=float, default=0.15,
                    help='Disable observers after this fraction of total_steps (0..1).')
    ap.add_argument('--bn_freeze_after', type=float, default=0.15,
                    help='Freeze BN stats after this fraction of total_steps (0..1).')

    # Resume
    ap.add_argument('--resume', type=str, default=None)
    ap.add_argument('--seed', type=int, default=0)

    # Moved: YAML CLI flags live in configio
    configio.add_yaml_cli(ap)
    return ap


# Template layout (kept here for domain-specific grouping/ordering)
_TEMPLATE_SECTIONS = [
    ("Core", ["tokenizer", "dataset", "seq_len", "epochs", "batch_size", "lr", "sched", "save", "log_interval"]),
    ("Data", ["cache_dir", "streaming", "limit_train", "limit_val", "val_steps"]),
    ("Model", ["channels", "pdrop_embed", "pdrop_block", "pdrop_head", "drop_path","export_graph"]),
    ("Training & Schedule", [
        "warmup", "warmup_pct", "total_steps", "steps_per_epoch", "patience",
        "grad_accum", "clip_grad", "weight_decay", "label_smoothing", "adam_eps", "betas"
    ]),
    ("OneCycle extras", ["pct_start", "div_factor", "final_div_factor"]),
    ("QAT", [
        "qat", "qat_backend", "dequantize_embeddings", "qgranularity", "qobserver",
        "obs_disable_after", "bn_freeze_after", "save_int8"
    ]),
    ("Logging & Plots", ["log_csv", "fresh_log", "plot_png", "step_csv"]),
    ("LR Finder", [
        "lr_finder", "lr_finder_steps", "lr_finder_start", "lr_finder_end", "lr_finder_clip",
        "lr_find_csv", "lr_find_png"
    ]),
    ("Checkpointing & Resume", ["ckpt_every_epochs", "resume", "seed"]),
]
_DEF_UNCOMMENT = {"tokenizer", "seq_len", "epochs", "batch_size", "lr", "sched", "save"}


def main():
    ap = build_parser()

    # Parse with YAML support (template writes use defaults only)
    args = configio.parse_args_with_yaml(
        parser=ap,
        template_sections=_TEMPLATE_SECTIONS,
        default_uncomment=_DEF_UNCOMMENT,
    )
    set_seed(args.seed)

    # ===== Run manifest start =====
    resolved_cfg = vars(args).copy()
    manifest = start_run(
        base_dir=args.run_base_dir,
        args=resolved_cfg,
        resolved_config=resolved_cfg,
        dataset_info={'id': args.dataset},
        tokenizer_info={'path': args.tokenizer},
        extra={'project': 'tiny-gsa'}
    )
    from pathlib import Path as _P
    run_dir = _P(manifest['run_dir'])
    # Default step CSV location under run_dir if not provided
    if getattr(args, 'step_csv', None) in (None, ''):
        args.step_csv = str(run_dir / 'steps.csv')
    # Default trace dir under run_dir if not provided
    if getattr(args, 'trace_dir', None) in (None, ''):
        args.trace_dir = str(run_dir / 'profile')
    if getattr(args, 'controller_json', None) in (None, ''):
        args.controller_json = str(run_dir / 'controller.json')
    if not getattr(args, 'schedule_csv', None):
        args.schedule_csv = str(run_dir / 'schedule.csv')
    if not getattr(args, 'eval_out', None):
        args.eval_out = str(run_dir / 'eval.jsonl')

    # ===== Run manifest end =====

    # Tokenizer & vocab
    tok = load_tokenizer(args.tokenizer)
    vocab_size = tok.get_vocab_size()
    print(f"[tokenizer] vocab_size={vocab_size} file={args.tokenizer}")
    try:
        from run_manifest import record_tokenizer_hash
        record_tokenizer_hash(manifest, args.tokenizer)
    except Exception: pass


    # Model
    model = TextConvGSA(
        vocab_size=vocab_size,
        seq_len=args.seq_len,
        channels=args.channels,
        pdrop_embed=args.pdrop_embed,
        pdrop_block=args.pdrop_block,
        pdrop_head=args.pdrop_head,
        drop_path_rate=args.drop_path,
    ).to(get_device())

    # QAT prepare (disables AMP automatically inside train loop)
    if args.qat:
        model = prepare_model_for_qat(
            model, backend=args.qat_backend,
            dequantize_embeddings=args.dequantize_embeddings,
            qconfig=build_qconfig(args.qgranularity, args.qobserver)
        )
        print(f"[qat] prepared (backend={args.qat_backend})")

    if args.export_graph:
        import torch.fx as fx
        gm = fx.symbolic_trace(model)
        with open(str(run_dir / "model_graph"), "w") as file:
            file.write(str(gm.graph))
        exit(0)

    # Datasets
    train_ds = HFTinyStoriesSubwordLM(args.dataset, 'train', tok, seq_len=args.seq_len,
                                      cache_dir=args.cache_dir, limit=args.limit_train, streaming=args.streaming)
    val_ds   = HFTinyStoriesSubwordLM(args.dataset, 'validation', tok, seq_len=args.seq_len,
                                      cache_dir=args.cache_dir, limit=args.limit_val, streaming=args.streaming)
    # dataset sizes -> manifest
    try:
        from run_manifest import record_dataset_info
        record_dataset_info(manifest, train_len=len(train_ds) if hasattr(train_ds,'__len__') else None,
                            val_len=len(val_ds) if hasattr(val_ds,'__len__') else None)
    except Exception: pass

    # LR Finder
    if args.lr_finder:
        from torch import optim, nn
        b1, b2 = (float(x) for x in args.betas.split(','))
        opt = optim.AdamW(model.parameters(), lr=args.lr, betas=(b1, b2), weight_decay=args.weight_decay, eps=args.adam_eps)
        ce = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
        from torch.utils.data import DataLoader
        pin_memory = torch.cuda.is_available()
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.workers, pin_memory=pin_memory, drop_last=True)
        print(f"[lr-finder] steps={args.lr_finder_steps} range=({args.lr_finder_start} → {args.lr_finder_end})")
        res = run_lr_finder_inplace(
            model, opt, ce, train_loader,
            steps=args.lr_finder_steps,
            start_lr=args.lr_finder_start,
            end_lr=args.lr_finder_end,
            clip_grad=args.lr_finder_clip,
            amp_enabled=(torch.cuda.is_available() and (not args.qat)),
            amp_dtype="fp16",
            device=get_device(),
            csv_path=args.lr_find_csv,
            png_path=args.lr_find_png,
        )
        print(f"[lr-finder] suggested max_lr ≈ {res.suggested:.3g} (min@{res.lr_min_loss:.3g}, steepest@{res.lr_steepest:.3g})")
        if res.diverged_at: print(f"[lr-finder] early stop at step {res.diverged_at}")
        print(f"[lr-finder] wrote CSV → {args.lr_find_csv}")
        if args.lr_find_png: print(f"[lr-finder] wrote PNG → {args.lr_find_png}")
        return

    # Train
    def _on_step_end(metrics):
        try:
            log_event(manifest, 'step_log', metrics)
        except Exception:
            pass
    def _on_epoch_end(info):
        try:
            log_event(manifest, 'epoch_end', info)
        except Exception:
            pass
    # Record schedule/QAT to manifest up front for reproducibility
    try:
        from run_manifest import record_schedule
        record_schedule(manifest, {
            'type': args.sched, 'warmup': args.warmup if args.warmup_pct is None else f"{args.warmup_pct:.3f}*total",
            'lr_min': args.lr_min, 'total_steps': args.total_steps, 'steps_per_epoch': args.steps_per_epoch,
            'qat': bool(args.qat), 'qat_backend': args.qat_backend if args.qat else None,
            'obs_disable_after': args.obs_disable_after, 'bn_freeze_after': args.bn_freeze_after
        })
    except Exception: pass

    # Optional dry run for agents
    if args.dry_run:
        from torch.utils.data import DataLoader
        pin_memory = torch.cuda.is_available()
        loader = DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=args.workers, pin_memory=pin_memory, drop_last=True)
        x,y = next(iter(loader)); x=x.to(get_device()); y=y.to(get_device())
        out = model(x); loss = torch.nn.CrossEntropyLoss()(out,y)
        loss.backward(); print("[dry_run] ok; loss=", float(loss)); return

    summary = train_loop(args=args, model=model, vocab_size=vocab_size, train_ds=train_ds, val_ds=val_ds,
                         on_train_start=lambda s: log_event(manifest, 'train_start', s),
                         on_step_end=_on_step_end, on_epoch_end=_on_epoch_end,
                         on_eval_end=lambda s: log_event(manifest, 'eval_end', s))

    # Plot (if requested)
    try:
        maybe_plot_csv(args.log_csv, args.plot_png)
    except Exception:
        pass

    # Record artifacts and finalize run
    try:
        record_artifact(manifest, 'log_csv', args.log_csv)
        if getattr(args, 'step_csv', None):
            record_artifact(manifest, 'step_csv', args.step_csv)
        # Profile directory (TensorBoard trace files)
        if getattr(args, 'trace_dir', None):
            record_artifact(manifest, 'chrome_trace', args.trace_dir)

        if os.path.exists(args.save + ".meta.json"):
            record_artifact(manifest, 'ckpt_meta', args.save + ".meta.json")
        if getattr(args, 'eval_out', None):
            record_artifact(manifest, 'eval_jsonl', args.eval_out)   
        if getattr(args, 'schedule_csv', None):
            record_artifact(manifest, 'schedule_csv', args.schedule_csv)
        # Best metric if available
        if isinstance(summary, dict) and 'best_val' in summary:
            record_best(manifest, 'val_loss', float(summary['best_val']), ckpt_path=args.save)
        append_registry(Path(args.run_base_dir) / 'registry.jsonl', manifest)
        finalize_run(manifest, status='success')
    except Exception:
        try:
            finalize_run(manifest, status='partial')
        except Exception:
            pass


if __name__ == "__main__":
    import torch.multiprocessing as mp
    try: mp.set_start_method('spawn', force=True)
    except RuntimeError: pass
    main()
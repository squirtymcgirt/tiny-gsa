
import os, time, math, signal, torch
from pathlib import Path
try:
    from step_logger import StepLogger
except Exception:
    StepLogger = None
try:
    from profiler_harness import ProfileNextSteps
except Exception:
    ProfileNextSteps = None
from torch import nn, optim
from torch.utils.data import DataLoader
from .amp_utils import autocast_ctx, make_scaler, get_device
from .logging_utils import init_csv
from .schedules import LRCosine, LRConstant, make_onecycle, export_schedule_csv
from .qat_utils import prepare_model_for_qat
from torch.ao.quantization import convert as qat_convert
import signal  # already imported in your file; keep it at module scope

def _dl_worker_init(_id: int) -> None:
    """Ensure Ctrl+C only hits the main process; workers ignore SIGINT."""
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except Exception:
        pass

global_step = 0

@torch.no_grad()
def evaluate(model, loader, device, label_smoothing=0.0, max_batches: int = 0):
    model.eval()
    ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    total, n = 0.0, 0
    for j, (x, y) in enumerate(loader, start=1):
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total += ce(logits, y).item() * x.size(0)
        n += x.size(0)
        if max_batches and j >= max_batches: break
    return total / max(1, n)


def train(*, args, model, vocab_size, train_ds, val_ds, on_train_start=None, on_step_end=None, on_epoch_end=None, on_eval_end=None):
    dev = get_device()
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=pin_memory, drop_last=True,
        persistent_workers=(args.workers > 0), worker_init_fn=_dl_worker_init
    )
    val_loader   = DataLoader(
        val_ds,   batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=pin_memory,
        persistent_workers=(args.workers > 0), worker_init_fn=_dl_worker_init
    )



    b1, b2 = (float(x) for x in args.betas.split(','))
    opt = optim.AdamW(model.parameters(), lr=args.lr, betas=(b1, b2), weight_decay=args.weight_decay, eps=args.adam_eps)
    ce = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    amp_enabled = (torch.cuda.is_available() and (not args.qat))
    scaler = make_scaler(enabled=amp_enabled)

    # Resume
    start_epoch, step = 1, 0
    warmup, total_steps = args.warmup, args.total_steps
    if args.resume and os.path.exists(args.resume):
        try:
            ck = torch.load(args.resume, map_location='cpu')
            model.load_state_dict(ck['model'])
            if 'opt' in ck and isinstance(ck['opt'], dict): opt.load_state_dict(ck['opt'])
            if 'scaler' in ck and ck['scaler'] is not None: scaler.load_state_dict(ck['scaler'])
            start_epoch = ck.get('epoch', 1); step = ck.get('step', 0)
            print(f"[resume] loaded {args.resume} (epoch={start_epoch} step={step})")
        except Exception as e:
            print(f"[resume] failed to load {args.resume} ({e}); continuing fresh)")

    # LR Finder early exit handled by caller

    # Logging
    os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
    csv_f, csv_w = init_csv(args.log_csv,
        fieldnames=['epoch','step',"total_steps",'lr','train_loss','val_loss','ppl','best_val','time'], fresh=args.fresh_log)

    # Optional rich per-step logger
    step_logger = None
    if getattr(args, 'step_csv', None) and StepLogger is not None:
        step_logger = StepLogger(csv_path=str(args.step_csv), world_size=1)

    best = float('inf'); bad_epochs = 0

    _stop_requested = {'flag': False}
    def _handler(signum, frame):
        _stop_requested['flag'] = True
        print(f"[signal] received {signum}, will save last checkpoint at epoch end.")
    try:
        signal.signal(signal.SIGINT, _handler)
        signal.signal(signal.SIGTERM, _handler)
    except Exception:
        pass

    # Steps per epoch
    steps_per_epoch = args.steps_per_epoch if args.steps_per_epoch > 0 else math.ceil(args.total_steps / max(1, args.epochs))

    # Warmup & lr_min
    warmup_steps = int(args.warmup_pct * total_steps) if (getattr(args, 'warmup_pct', None) is not None) else warmup
    lr_min = args.lr_min if args.lr_min is not None else max(args.lr/75.0, 1e-6)

    # QAT toggles
    disable_obs_step = int(max(0, min(1.0, args.obs_disable_after)) * total_steps)
    freeze_bn_step   = int(max(0, min(1.0, args.bn_freeze_after)) * total_steps)

    # Schedulers
    onecycle = None
    if args.sched == 'onecycle':
        onecycle = make_onecycle(opt, max_lr=args.lr, total_steps=total_steps,
                                 pct_start=args.pct_start, div_factor=args.div_factor, final_div_factor=args.final_div_factor)
    elif args.sched == 'cosine':
        lr_fn = LRCosine(args.lr, warmup_steps, total_steps, lr_min)
    elif args.sched == 'constant':
        lr_fn = LRConstant(args.lr, warmup_steps)
    else:
        lr_fn = LRConstant(args.lr, 0)

    print(f"[schedule] val_steps={args.val_steps}", flush=True)
    print(f"[schedule] total_steps={total_steps} warmup={warmup_steps} steps_per_epoch={steps_per_epoch} sched={getattr(args,'sched','cosine')}", flush=True)
    
    # Optional "plan only": dump schedule.csv and exit
    if getattr(args, "plan_only", False):
        try:
            export_schedule_csv(getattr(args,"schedule_csv","schedule.csv"),
                                total_steps=total_steps, lr_fn=None if onecycle else lr_fn, onecycle=onecycle)
            print("[plan] wrote schedule →", getattr(args,"schedule_csv","schedule.csv"))
        except Exception: pass
        return {'best_val': float('inf'), 'global_step': int(step)}

    ##############################
    
    # Optional short Chrome-trace capture
    prof = None
    if getattr(args, 'profile_steps', 0) and ProfileNextSteps is not None:
        trace_dir = Path(getattr(args, 'trace_dir', 'trace'))
        trace_dir.mkdir(parents=True, exist_ok=True)
        prof = ProfileNextSteps(out_path=str(trace_dir / 'trace'), wait=getattr(args,'profile_wait',5), warmup=getattr(args,'profile_warmup',5), active=max(int(args.profile_steps) - int(getattr(args,'profile_wait',5)) - int(getattr(args,'profile_warmup',5)), 1))
        prof.__enter__()
    
    obs_disabled = False
    bn_frozen   = False

    global_step = step  # your optimizer-step counter from resume (not batch idx)

    if on_train_start is not None:
        try: on_train_start({'total_steps': total_steps, 'warmup': warmup_steps, 'steps_per_epoch': steps_per_epoch})
        except Exception: pass
    # Optional controller file
    controller_path = getattr(args, "controller_json", None)
    _pending_actions = []

    def _apply_action(act: dict):
        nonlocal lr_fn
        if not isinstance(act, dict): return
        kind = act.get("type") or next(iter(act.keys()), None)
        if "adjust_lr" in act or kind == "adjust_lr":
            new_lr = float(act.get("adjust_lr") or act.get("value"))
            for pg in opt.param_groups: pg['lr'] = new_lr
        if "request_profile" in act:
            print("[controller] profile request received (noop if profiler disabled)")
        # add more as needed (toggle_qat, change_sched_param, etc.)


    try:
        for epoch in range(start_epoch, args.epochs + 1):

            model.train()
            run_loss_sum = 0.0; run_count = 0
            last_lr = 0.0; last_log_t = time.perf_counter()
            epoch_opt_steps = 0
            opt.zero_grad(set_to_none=True)
            try:
                t_after_compute = time.perf_counter()
                for i, (x, y) in enumerate(train_loader, start=1):
                    t_fetch_start = time.perf_counter()
                    # mid-run control file (optional)
                    if controller_path and os.path.exists(controller_path):
                        try:
                            import json; ctrl = json.loads(Path(controller_path).read_text())
                            at_step = int(ctrl.get("at_step", 0))
                            if at_step <= global_step:
                                _apply_action(ctrl.get("set", ctrl))
                                Path(controller_path).unlink(missing_ok=True)
                        except Exception: pass
                    if _stop_requested['flag']: break
                    if args.qat:
                        if (not bn_frozen) and global_step >= freeze_bn_step:
                            torch.ao.quantization.freeze_bn_stats(model)
                            bn_frozen = True
                            print(f"[qat] BN stats frozen at step {global_step}")

                        if (not obs_disabled) and global_step >= disable_obs_step:
                            torch.ao.quantization.disable_observer(model)
                            obs_disabled = True
                            print(f"[qat] observers disabled at step {global_step}")

                    # data timing
                    dt_data = time.perf_counter() - t_fetch_start
                    x, y = x.to(dev), y.to(dev)

                    with autocast_ctx(enabled=amp_enabled):
                        logits = model(x)
                        loss = ce(logits, y) / max(1, args.grad_accum)
                        if torch.isnan(loss) or torch.isinf(loss):
                            print("[sentinel] NaN/Inf loss detected; stopping.")
                            _stop_requested['flag'] = True

                    scaler.scale(loss).backward()

                    do_step = (i % max(1, args.grad_accum) == 0) or (epoch_opt_steps + 1 >= steps_per_epoch) or (step + 1 >= total_steps)
                    if do_step:
                        if onecycle is None:
                            new_lr = lr_fn(global_step)
                            for pg in opt.param_groups: pg['lr'] = new_lr
                        if args.clip_grad and args.clip_grad > 0:
                            scaler.unscale_(opt)
                            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad).item()
                        scaler.step(opt)
                        scaler.update()
                        opt.zero_grad(set_to_none=True)

                        if onecycle is not None: onecycle.step()

                        global_step += 1; 
                        epoch_opt_steps += 1

                    # compute timing
                    dt_compute = time.perf_counter() - t_fetch_start
                    do_log = (epoch_opt_steps == 1) or (epoch_opt_steps % max(1, getattr(args, 'log_interval', 100)) == 0) or (step >= total_steps)
                    if do_log:
                        now = time.perf_counter(); dt = max(1e-9, now - last_log_t)
                        bs_for_rate = getattr(args, 'batch_size', 1); seq_len_for_rate = getattr(args, 'seq_len', 0)
                        seq_per_s = bs_for_rate / dt; tok_per_s = (bs_for_rate * (seq_len_for_rate + 1)) / dt
                        mem_mb = 0.0
                        try:
                            if torch.cuda.is_available():
                                mem_mb = torch.cuda.memory_allocated() / (1024.0 * 1024.0)
                        except Exception: pass
                        last_lr = opt.param_groups[0]['lr']
                        full_loss = float(loss.detach()) * max(1, args.grad_accum)
                        avg_loss = run_loss_sum / max(1, run_count) if run_count else full_loss
                        msg = (f"[step] e{epoch:03d} i{epoch_opt_steps:05d}/{steps_per_epoch:05d} "
                            f"step={global_step:06d} lr={last_lr:.6g} "
                            f"loss={full_loss:.4f} avg={avg_loss:.4f} "
                            f"seq/s={seq_per_s:.1f} tok/s={tok_per_s:.1f} mem={mem_mb:.1f}MB")
                        print(msg, flush=True)
                        if step_logger is not None:
                            try:
                                step_logger.log(step=global_step, epoch=epoch, batch_idx=i,
                                                loss=full_loss, lr=last_lr,
                                                dt_data=dt_data, dt_compute=dt_compute, step_time=dt,
                                                seqs=bs_for_rate, tokens=bs_for_rate * (seq_len_for_rate + 1),
                                                grad_norm=grad_norm if 'grad_norm' in locals() else None,
                                                amp_enabled=amp_enabled,
                                                nan_inf_flag=bool(_stop_requested['flag']),
                                                clip_events=1 if (args.clip_grad and args.clip_grad>0) else 0,
                                                notes=None)
                            except Exception:
                                pass
                        if on_step_end is not None:
                            try:
                                on_step_end({
                                    'epoch': epoch, 'epoch_step': epoch_opt_steps, 'global_step': global_step,
                                    'lr': last_lr, 'loss': full_loss, 'avg_loss': avg_loss,
                                    'secs': dt, 'seq_per_s': seq_per_s, 'tok_per_s': tok_per_s,
                                    'mem_mb': mem_mb
                                })
                            except Exception:
                                pass
                        last_log_t = now

                    run_loss_sum += float(loss.detach()) * max(1, args.grad_accum); run_count += 1
                    # profiler tick
                    if 'prof' in locals() and prof is not None:
                        try:
                            prof.step()
                        except Exception:
                            pass
                    if epoch_opt_steps >= steps_per_epoch: break
                    if global_step >= total_steps: break
            except (KeyboardInterrupt, RuntimeError) as e:
                # If Ctrl+C arrives during a fetch, workers can error out.
                # Treat it as a graceful stop and checkpoint at epoch end.
                if isinstance(e, RuntimeError) and "DataLoader worker" not in str(e):
                    raise
                _stop_requested['flag'] = True
                print("[signal] interrupt during data fetch; will checkpoint at epoch end.")

            #val_loss = evaluate(model, val_loader, dev, label_smoothing=args.label_smoothing, max_batches=args.val_steps)
            if _stop_requested.get('flag', True):
                # Skip validation on interrupt; log running avg so CSV stays sane.
                val_loss = (run_loss_sum / max(1, run_count)) if run_count else float('inf')
            else:
                val_loss = evaluate(model, val_loader, dev, label_smoothing=args.label_smoothing, max_batches=args.val_steps)
            try:
                import json, time as _t
                out = {'epoch': int(epoch), 'global_step': int(global_step),
                       'val_loss': float(val_loss), 'ppl': float(math.exp(val_loss)),
                       't': _t.time()}
                eval_path = getattr(args, "eval_out", None) or str(Path(os.path.dirname(args.save) or ".") / "eval.jsonl")
                with open(eval_path, "a") as f: f.write(json.dumps(out) + "\n")
                if on_eval_end is not None:
                    on_eval_end(out)
            except Exception: pass
            
            
            
            if on_epoch_end is not None:
                try:
                    on_epoch_end({'epoch': epoch, 'global_step': global_step, 'val_loss': float(val_loss)})
                except Exception:
                    pass
            ppl = float(math.exp(val_loss)); epoch_time = time.time()
            csv_w.writerow({'epoch': epoch, 'step': epoch_opt_steps, 'total_steps': global_step,'lr': last_lr,
                            'train_loss': (run_loss_sum / max(1, run_count)) if run_count else None,
                            'val_loss': float(val_loss), 'ppl': ppl, 'best_val': min(best, float(val_loss)),
                            'time': epoch_time}); csv_f.flush()

            if val_loss < best:
                best = float(val_loss); bad_epochs = 0
                ck = {'model': model.state_dict(),
                            'opt': opt.state_dict(),
                            'scaler': scaler.state_dict() if scaler is not None else None,
                            'cfg': {'seq_len': args.seq_len, 'channels': args.channels, 'vocab_size': vocab_size},
                            'epoch': epoch, 'step': epoch_opt_steps}
                torch.save(ck, args.save)
                try:
                    import json; meta = {"run_id": getattr(args,"run_id",None), "epoch": epoch,
                                         "global_step": int(global_step), "best_metric_so_far": float(best)}
                    with open(args.save + ".meta.json", "w") as f: f.write(json.dumps(meta, indent=2))
                except Exception: pass

                print("[saved]", args.save)
            else:
                bad_epochs += 1; print(f"[early] no improvement ({bad_epochs}/{args.patience})")
                if bad_epochs >= args.patience:
                    print("[early] stopping training."); break
                
            # Periodic epoch checkpoint (does not replace best)
            if getattr(args, "ckpt_every_epochs", 0) and args.ckpt_every_epochs > 0 and (epoch % args.ckpt_every_epochs == 0):
                ckpt_path = os.path.splitext(args.save)[0] + f"_e{epoch}.pt"
                torch.save({'model': model.state_dict(),
                            'opt': opt.state_dict(),
                            'scaler': scaler.state_dict() if scaler is not None else None,
                            'cfg': {'seq_len': args.seq_len, 'channels': args.channels, 'vocab_size': vocab_size},
                            'epoch': epoch, 'step': epoch_opt_steps}, ckpt_path)
                print("[ckpt]", ckpt_path)

            if _stop_requested.get('flag', False):
                last_ck = os.path.splitext(args.save)[0] + f"_last_e{epoch}.pt"
                torch.save({'model': model.state_dict(),
                            'opt': opt.state_dict(),
                            'scaler': scaler.state_dict() if scaler is not None else None,
                            'cfg': {'seq_len': args.seq_len, 'channels': args.channels, 'vocab_size': vocab_size},
                            'epoch': epoch, 'step': epoch_opt_steps}, last_ck)
                print('[signal] saved', last_ck); break
            if global_step >= total_steps: break
    finally:
        try: csv_f.close()
        except Exception: pass
        try:
            if step_logger: step_logger.close()
        except Exception: pass
        try:
            if 'prof' in locals() and prof is not None:
                prof.__exit__(None, None, None)
        except Exception:
            pass

    # Optional convert after training for QAT
    if args.qat and args.save_int8:
        model.eval()
        qmodel = qat_convert(model, inplace=False)
        torch.save({'model': qmodel.state_dict(),
                    'cfg': {'seq_len': args.seq_len, 'channels': args.channels, 'vocab_size': vocab_size}}, args.save_int8)
        print("[convert] saved int8 quantized model ->", args.save_int8)

    return {'best_val': float(best), 'global_step': int(global_step)}

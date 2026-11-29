#!/usr/bin/env python3
"""Name That LLM — Qwen LoRA 18-way classifier, trained on DGX Spark GB10.

What it does
------------
* 18-class sequence classification (one document -> one of the 18 frontier LLMs).
  No prompt-group / sibling residual is used at any point, so inference on the
  hidden test behaves exactly like inference on a single document.
* 5-fold StratifiedGroupKFold grouped by ``prompt_id``.  Default fold seed 0 with
  appearance-order group encoding reproduces the folds used by the DeBERTa
  pipeline (kaggle_deberta/main.py v7-v12), so the probabilities produced here
  can be blended with that pipeline's cross-validation probabilities row for row.
* LoRA on a bf16 base (no quantisation needed on 128GB unified memory).
  ``--lora_targets all-linear`` adapts attention + MLP projections; the 18-way
  head travels inside the adapter (``modules_to_save=['score']``), so one small
  folder per fold is all Kaggle needs.
* Balanced Accuracy (the competition metric) is tracked every epoch.  After the
  folds finish we fit a probability temperature (only matters for blending) and
  test, with a nested check, whether per-class offset tuning adds anything.

Outputs (under --out_dir)
-------------------------
  fold{k}/adapter/            PEFT adapter + 18-way head (what Kaggle loads)
  fold{k}/val_logits.npy      float32 (n_val, 18)
  fold{k}/val_idx.npy         row indices into train.csv
  fold{k}/metrics.json
  cv_probs_lora.npy           float32 (2699, 18) cross-validated probabilities
  cv_logits_lora.npy          float32 (2699, 18) raw logits (NaN for held-out rows)
  cv_score.json               cross-validation balanced accuracy, per fold, calibration
  calib.json                  temperature / class bias actually used at inference
  folds.json                  exact fold assignment (audit trail)
  run_config.json             every hyper-parameter of this run
  kaggle_adapter_bundle/      upload this folder as a private Kaggle dataset

Typical use on the DGX (one command):
    ./run_dgx.sh                        # 5 folds, Qwen2.5-3B, ~45 min
    ./run_dgx.sh --model Qwen/Qwen2.5-7B
    python train_dgx.py --dry_run       # plumbing test: random 2-layer model, CPU ok
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------- utils
def log(*a):
    print(*a, flush=True)


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_int_list(s: str) -> list:
    return [int(x) for x in str(s).replace(" ", "").split(",") if x != ""]


def human_time(sec: float) -> str:
    sec = int(max(0, sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}h{m:02d}m{s:02d}s" if h else f"{m:d}m{s:02d}s"


# ------------------------------------------------------------------------------ data
def load_data(data_dir: Path):
    train = pd.read_csv(data_dir / "train.csv")
    test_path = data_dir / "test.csv"
    test = pd.read_csv(test_path) if test_path.exists() else None
    classes = sorted(train["model"].unique())
    label_map = {c: i for i, c in enumerate(classes)}
    y = train["model"].map(label_map).to_numpy()
    return train, test, classes, y


def group_ids(train: pd.DataFrame, encoding: str) -> np.ndarray:
    """prompt_id -> integer group id.

    ``appearance`` = pd.factorize order, what kaggle_deberta/main.py used for
    v7-v12 (default, so folds match that pipeline).  ``sorted`` = sklearn's own
    string encoding, what exp/common.py used.
    """
    if encoding == "appearance":
        return pd.factorize(train["prompt_id"])[0]
    if encoding == "sorted":
        vals = sorted(train["prompt_id"].astype(str).unique())
        m = {v: i for i, v in enumerate(vals)}
        return train["prompt_id"].astype(str).map(m).to_numpy()
    raise ValueError(f"unknown group encoding {encoding}")


def make_folds(y, groups, n_splits: int, seed: int):
    from sklearn.model_selection import StratifiedGroupKFold

    return list(
        StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(
            np.zeros(len(y)), y, groups
        )
    )


def encode_texts(tokenizer, texts, max_len: int):
    enc = []
    for t in texts:
        enc.append(
            tokenizer(
                str(t),
                truncation=True,
                max_length=max_len,
                add_special_tokens=True,
                return_attention_mask=True,
            )
        )
    return enc


class EncodedDataset:
    """Map-style dataset over pre-tokenised rows (padding happens in the collator)."""

    def __init__(self, encodings, labels=None):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, i):
        item = dict(self.encodings[i])
        if self.labels is not None:
            item["labels"] = int(self.labels[i])
        return item


# ----------------------------------------------------------------------------- model
def torch_dtype(name: str):
    import torch

    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def resolve_dtype(requested: str, device: str) -> str:
    """auto -> bf16 on CUDA with bf16 support, else fp16, else fp32."""
    import torch

    if requested != "auto":
        return requested
    if device.startswith("cuda") and torch.cuda.is_available():
        try:
            if torch.cuda.is_bf16_supported():
                return "bf16"
        except Exception:
            pass
        return "fp16"
    return "fp32"


def _from_pretrained_any(model_cls, path, dtype=None, **kw):
    """transformers 4.x wants torch_dtype=, 5.x wants dtype=.  Accept both."""
    try:
        if dtype is None:
            return model_cls.from_pretrained(path, **kw)
        try:
            return model_cls.from_pretrained(path, dtype=dtype, **kw)
        except TypeError:
            return model_cls.from_pretrained(path, torch_dtype=dtype, **kw)
    except (ValueError, OSError) as e:
        msg = str(e)
        if "attn_implementation" in msg and "attn_implementation" in kw:
            kw.pop("attn_implementation", None)
            log("[warn] attention backend not available, retrying with the default")
            return _from_pretrained_any(model_cls, path, dtype=dtype, **kw)
        raise


def tiny_config(tokenizer, num_labels: int):
    """Random 2-layer Qwen2 used by --dry_run so all the plumbing can be tested
    without downloading a 3B checkpoint."""
    from transformers import AutoConfig

    cfg = AutoConfig.for_model(
        "qwen2",
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=len(tokenizer),
        max_position_embeddings=4096,
        tie_word_embeddings=False,
    )
    cfg.num_labels = num_labels
    cfg.pad_token_id = tokenizer.pad_token_id
    return cfg


def build_model(args, tokenizer, num_labels: int, device: str, trainable: bool = True):
    from transformers import AutoConfig, AutoModelForSequenceClassification
    from peft import LoraConfig, TaskType, get_peft_model

    dtype = torch_dtype(resolve_dtype(args.dtype, device))

    if args.dry_run:
        cfg = tiny_config(tokenizer, num_labels)
        base = AutoModelForSequenceClassification.from_config(cfg).to(dtype)
        base_name = "tiny-random-qwen2"
    else:
        cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=bool(args.trust_remote_code))
        cfg.num_labels = num_labels
        if getattr(cfg, "pad_token_id", None) is None:
            cfg.pad_token_id = tokenizer.pad_token_id
        base = _from_pretrained_any(
            AutoModelForSequenceClassification,
            args.model,
            dtype=dtype,
            config=cfg,
            attn_implementation=args.attn,
            ignore_mismatched_sizes=True,
            trust_remote_code=bool(args.trust_remote_code),
        )
        base_name = args.model

    if hasattr(base.config, "use_cache"):
        base.config.use_cache = False

    if not trainable:
        return base, base_name

    lora_kw = dict(
        task_type=TaskType.SEQ_CLS,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        modules_to_save=["score"],  # the 18-way head travels with the adapter
    )
    if args.lora_targets == "all-linear":
        lora_kw["target_modules"] = "all-linear"
    else:
        lora_kw["target_modules"] = [t.strip() for t in args.lora_targets.split(",") if t.strip()]
    model = get_peft_model(base, LoraConfig(**lora_kw))
    return model, base_name


def maybe_enable_grad_ckpt(model, mode: str, total_params: int) -> bool:
    want = mode == "1" or (mode == "auto" and total_params > 6e9)
    if want:
        try:
            model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
        except Exception as e:  # pragma: no cover
            log(f"[warn] gradient checkpointing unavailable: {e}")
            return False
    return want


# --------------------------------------------------------------------------- metrics
def balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    from sklearn.metrics import balanced_accuracy_score

    return float(balanced_accuracy_score(y, pred))


def per_class_recall(y: np.ndarray, pred: np.ndarray, n_classes: int):
    from sklearn.metrics import recall_score

    return [
        float(v) for v in recall_score(y, pred, labels=np.arange(n_classes), average=None, zero_division=0)
    ]


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature minimising NLL of softmax(logits / T).  Monotone, so it never
    changes an argmax; it matters when probabilities are blended with another
    model's probabilities."""

    def nll(log_t):
        t = math.exp(float(log_t))
        z = logits / t
        z = z - z.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        return float(-logp[np.arange(len(y)), y].mean())

    try:
        from scipy.optimize import minimize_scalar

        r = minimize_scalar(nll, bounds=(-1.6, 1.6), method="bounded")
        return float(round(math.exp(float(r.x)), 4))
    except Exception:  # pragma: no cover - scipy is present with scikit-learn
        grid = np.exp(np.linspace(-1.6, 1.6, 65))
        vals = [nll(math.log(t)) for t in grid]
        return float(round(float(grid[int(np.argmin(vals))]), 4))


def fit_class_bias(logits: np.ndarray, y: np.ndarray, iters: int = 80, grid=(0.05, 0.1, 0.2, 0.4)):
    """Greedy per-class additive offsets maximising balanced accuracy.
    Returns (bias, score on the data it was fitted on) — the latter is optimistic,
    see nested_bias_check()."""
    n_classes = logits.shape[1]
    bias = np.zeros(n_classes, dtype=np.float64)
    best = balanced_accuracy(y, (logits + bias).argmax(1))
    for _ in range(iters):
        improved = False
        for c in range(n_classes):
            for d in grid:
                for sign in (1.0, -1.0):
                    cand = bias.copy()
                    cand[c] += sign * d
                    sc = balanced_accuracy(y, (logits + cand).argmax(1))
                    if sc > best + 1e-9:
                        best, bias, improved = sc, cand, True
        if not improved:
            break
    return bias, best


def nested_bias_check(logits: np.ndarray, y: np.ndarray, rows: list) -> dict:
    """Fit the offsets on 4 folds and score the 5th: honest estimate of what
    offset tuning does on unseen prompts."""
    scores = []
    for i, val in enumerate(rows):
        fit_rows = np.concatenate([r for j, r in enumerate(rows) if j != i])
        bias, _ = fit_class_bias(logits[fit_rows], y[fit_rows])
        scores.append(balanced_accuracy(y[val], (logits[val] + bias).argmax(1)))
    return {"fold_scores": [round(s, 4) for s in scores], "mean": float(np.mean(scores))}


# -------------------------------------------------------------------------- training
def evaluate(model, loader, device: str, amp_dtype=None) -> np.ndarray:
    """Return float32 logits in loader order."""
    import torch

    model.eval()
    out = []
    with torch.inference_mode():
        for batch in loader:
            batch = move_batch(batch, device)
            with torch.autocast(device_type=device.split(":")[0], dtype=amp_dtype or torch.float32,
                                enabled=amp_dtype is not None):
                logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            out.append(logits.float().cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, 18), dtype=np.float32)


def move_batch(batch, device):
    import torch

    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def train_fold(args, fold: int, tr_idx, va_idx, encodings, y, classes, tokenizer, device, out_dir: Path):
    import torch
    from torch.utils.data import DataLoader
    from transformers import DataCollatorWithPadding

    t0 = time.time()
    set_seed(args.seed + fold)

    model, base_name = build_model(args, tokenizer, len(classes), device)
    n_train, n_total = (sum(p.numel() for p in model.parameters() if p.requires_grad),
                        sum(p.numel() for p in model.parameters()))
    if fold == 0:
        log(f"[model] {base_name} | trainable {n_train/1e6:.2f}M / {n_total/1e9:.2f}B ({100*n_train/n_total:.2f}%)")
    ckpt = maybe_enable_grad_ckpt(model, args.grad_ckpt, n_total)
    model.to(device)

    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)
    ds_tr = EncodedDataset([encodings[i] for i in tr_idx], y[tr_idx])
    ds_va = EncodedDataset([encodings[i] for i in va_idx], y[va_idx])
    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, collate_fn=collator,
                       num_workers=args.num_workers, pin_memory=device.startswith("cuda"),
                       drop_last=False)
    dl_va = DataLoader(ds_va, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collator,
                       num_workers=args.num_workers, pin_memory=device.startswith("cuda"))

    # class weights (optional; train classes are already balanced 150/150/...)
    weight = None
    if args.class_weight != "none":
        cnt = np.bincount(y[tr_idx], minlength=len(classes)).astype(np.float64)
        if args.class_weight == "inv":
            w = cnt.sum() / (len(classes) * np.maximum(cnt, 1))
        else:  # sqrt: gentler hedge against an unbalanced hidden test
            w = np.sqrt(cnt.sum() / (len(classes) * np.maximum(cnt, 1)))
        weight = torch.tensor(w / w.mean(), dtype=torch.float32, device=device)
    lossf = torch.nn.CrossEntropyLoss(weight=weight, label_smoothing=args.label_smoothing)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))
    epochs = max(1, int(round(args.epochs)))
    steps_per_epoch = math.ceil(len(ds_tr) / args.batch_size)
    total_steps = max(1, steps_per_epoch * epochs // args.grad_accum)
    warmup = max(1, int(total_steps * args.warmup_ratio))
    amp_enabled = device.startswith("cuda") and resolve_dtype(args.dtype, device) in ("bf16", "fp16")
    amp_dtype = torch.bfloat16 if resolve_dtype(args.dtype, device) == "bf16" else torch.float16
    eval_amp = amp_dtype if amp_enabled else None
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and amp_dtype == torch.float16))

    log(f"\n===== fold {fold}: train {len(tr_idx)} / val {len(va_idx)} | "
        f"{epochs} ep x {steps_per_epoch} step x bs {args.batch_size} x accum {args.grad_accum} "
        f"= {total_steps} optimizer steps | warmup {warmup} | grad_ckpt {ckpt} =====")

    step = 0
    hist = []
    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss, nb = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(dl_tr):
            batch = move_batch(batch, device)
            with torch.autocast(device_type=device.split(":")[0], dtype=amp_dtype, enabled=amp_enabled):
                logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
                loss = lossf(logits.float(), batch["labels"])
            (loss / args.grad_accum).backward()
            ep_loss += float(loss.detach())
            nb += 1
            if (i + 1) % args.grad_accum == 0 or (i + 1) == len(dl_tr):
                if args.clip > 0:
                    torch.nn.utils.clip_grad_norm_(params, args.clip)
                # manual linear-warmup + cosine decay (no transformers scheduler dependency)
                frac = step / max(1, total_steps - 1)
                cur_lr = args.lr * (min(1.0, (step + 1) / warmup) if step < warmup
                                    else 0.5 * (1.0 + math.cos(math.pi * frac)))
                for g in opt.param_groups:
                    g["lr"] = cur_lr
                if scaler.is_enabled():
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if (i + 1) % (args.log_every * args.grad_accum) == 0 or (i + 1) == len(dl_tr):
                    done = (epoch - 1) * len(dl_tr) + i + 1
                    rate = done / max(1e-9, time.time() - t0)
                    eta = (epochs * len(dl_tr) - done) / max(1e-9, rate)
                    log(f"  ep{epoch} {i+1}/{len(dl_tr)} loss {ep_loss/max(nb,1):.4f} "
                        f"lr {cur_lr:.2e} {rate:.1f} it/s eta {human_time(eta)}")
        val_logits = evaluate(model, dl_va, device, eval_amp)
        acc = balanced_accuracy(y[va_idx], val_logits.argmax(1))
        hist.append({"epoch": epoch, "train_loss": round(ep_loss / max(nb, 1), 4), "val_bal_acc": round(acc, 4)})
        log(f"  fold {fold} epoch {epoch}: train loss {ep_loss/max(nb,1):.4f} | "
            f"val balanced accuracy {acc:.4f}")

    fold_dir = out_dir / f"fold{fold}"
    adapter_dir = fold_dir / "adapter"
    if adapter_dir.exists():
        shutil.rmtree(adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir)
    np.save(fold_dir / "val_logits.npy", val_logits.astype(np.float32))
    np.save(fold_dir / "val_idx.npy", np.asarray(va_idx))
    metrics = {
        "fold": fold,
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "epochs": hist,
        "val_balanced_accuracy": round(float(hist[-1]["val_bal_acc"]), 4),
        "val_per_class_recall": [round(v, 4) for v in per_class_recall(y[va_idx], val_logits.argmax(1), len(classes))],
        "base_model": base_name,
        "seconds": round(time.time() - t0, 1),
    }
    with open(fold_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=1)
    log(f"  fold {fold} done in {human_time(time.time() - t0)} -> {adapter_dir}")

    # free GPU memory before the next fold
    del model, opt, dl_tr, dl_va
    gc.collect()
    if device.startswith("cuda"):
        import torch as _t

        _t.cuda.empty_cache()
    return val_logits, np.asarray(va_idx), metrics


# ---------------------------------------------------------------------------- bundle
def make_bundle(out_dir: Path, classes, args, base_name: str, calib: dict, dataset_id: str,
                dtype_used: str = "auto"):
    bundle = out_dir / "kaggle_adapter_bundle"
    if bundle.exists():
        shutil.rmtree(bundle)
    (bundle / "adapters").mkdir(parents=True)
    total = 0
    for fold_dir in sorted(out_dir.glob("fold*")):
        if not (fold_dir / "adapter" / "adapter_config.json").exists():
            continue
        dst = bundle / "adapters" / fold_dir.name
        shutil.copytree(fold_dir / "adapter", dst)
        total += sum(p.stat().st_size for p in dst.rglob("*") if p.is_file())
    with open(bundle / "classes.json", "w") as f:
        json.dump(classes, f, indent=1)
    with open(bundle / "calib.json", "w") as f:
        json.dump(calib, f, indent=1)
    with open(bundle / "base_model.json", "w") as f:
        json.dump(
            {
                "model": base_name,
                "max_len": args.max_len,
                "num_labels": len(classes),
                "pooling": "last_token (Qwen2ForSequenceClassification)",
                "trained_on": time.strftime("%Y-%m-%d %H:%M:%S"),
                "fold_seed": args.fold_seed,
                "fold_group_encoding": args.group_encoding,
                "dtype_trained": dtype_used,
                "label_order": "sorted(train.model.unique()) — same as every other member of this competition",
            },
            f,
            indent=1,
        )
    (bundle / "README.txt").write_text(
        "Name That LLM — Qwen LoRA adapters (18-class head included).\n"
        "Load with infer_kaggle.py.  Base model must be the same checkpoint as base_model.json 'model'.\n"
        f"adapters: {sorted(p.name for p in (bundle/'adapters').glob('fold*'))}\n"
        f"adapter size: {total/1e6:.1f} MB\n"
    )
    with open(bundle / "dataset-metadata.json", "w") as f:
        json.dump(
            {
                "title": "Name That LLM Qwen LoRA adapters",
                "id": dataset_id,
                "licenses": [{"name": "CC0-1.0"}],
            },
            f,
            indent=1,
        )
    log(f"[bundle] {bundle} ({total/1e6:.1f} MB of adapters)")
    return bundle, total


def make_base_dataset_metadata(path: Path, dataset_id: str, model: str):
    with open(path / "dataset-metadata.json", "w") as f:
        json.dump({"title": f"{model.split('/')[-1]} HF checkpoint", "id": dataset_id,
                   "licenses": [{"name": "other"}]}, f, indent=1)


# ------------------------------------------------------------------------------ main
def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-3B", help="HF id or local path of the base model")
    p.add_argument("--tokenizer", default=None, help="defaults to --model")
    p.add_argument("--data_dir", default=None, help="folder with train.csv/test.csv (default: ../data)")
    p.add_argument("--out_dir", default=None, help="default: runs/<model-tag>")
    p.add_argument("--folds", default="0,1,2,3,4", help="which folds to train, e.g. 0,1,2")
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--eval_batch_size", type=int, default=32)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--max_len", type=int, default=512, help="train texts are 44-381 Qwen tokens; 512 is exact")
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--lora_targets", default="all-linear", help="all-linear | q_proj,k_proj,v_proj,o_proj")
    p.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    p.add_argument("--attn", default="sdpa", help="sdpa | eager | flash_attention_2")
    p.add_argument("--grad_ckpt", default="auto", choices=["auto", "0", "1"])
    p.add_argument("--class_weight", default="none", choices=["none", "sqrt", "inv"])
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42, help="weight init / data order seed")
    p.add_argument("--fold_seed", type=int, default=0, help="0 = same folds as the DeBERTa v7-v12 pipeline")
    p.add_argument("--group_encoding", default="appearance", choices=["appearance", "sorted"])
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--limit", type=int, default=0, help="smoke test: keep only the first N prompt groups")
    p.add_argument("--resume", action="store_true", help="skip folds whose adapter already exists")
    p.add_argument("--tune_class_bias", action="store_true",
                   help="keep per-class offsets if the nested check says they help")
    p.add_argument("--no_bundle", action="store_true")
    p.add_argument("--kaggle_dataset_id", default="soonkiji/ntl-qwen-lora-adapters")
    p.add_argument("--prepare_base_dataset", default=None, metavar="DIR",
                   help="write dataset-metadata.json into an already-downloaded HF checkpoint folder and exit")
    p.add_argument("--kaggle_base_id", default="soonkiji/ntl-qwen25-3b-hf")
    p.add_argument("--dry_run", action="store_true",
                   help="random 2-layer model, 2 folds x 1 epoch on a few prompt groups (plumbing test)")
    p.add_argument("--device", default="auto")
    p.add_argument("--trust_remote_code", type=int, default=0)
    return p.parse_args(argv)


def main(argv=None):
    args = get_args(argv)

    import torch
    from transformers import AutoTokenizer, DataCollatorWithPadding  # noqa: F401  (import check)

    here = Path(__file__).resolve().parent
    if args.prepare_base_dataset:
        d = Path(args.prepare_base_dataset).expanduser().resolve()
        if not (d / "config.json").exists():
            raise SystemExit(f"{d} does not look like a HF checkpoint (no config.json)")
        make_base_dataset_metadata(d, args.kaggle_base_id, args.model)
        log(f"[kaggle] wrote {d/'dataset-metadata.json'} (id {args.kaggle_base_id})")
        log(f"[kaggle] next: kaggle datasets create -p {d} --dir-mode tar")
        return None
    data_dir = Path(args.data_dir).resolve() if args.data_dir else here.parent / "data"
    if args.dry_run:
        args.epochs = min(args.epochs, 1.0)
        args.folds = "0,1"
        args.limit = args.limit or 180
        args.num_workers = 0
        args.batch_size = min(args.batch_size, 4)
        args.eval_batch_size = 8
        args.warmup_ratio = 0.1
        args.out_dir = str(args.out_dir or here / "runs" / "dry_run")
    tag = (args.model or "model").split("/")[-1].replace(".", "") + (f"_r{args.lora_r}"
          + ("_inv" if args.class_weight == "inv" else "")
          + ("_sqrt" if args.class_weight == "sqrt" else "")
          + (f"_ep{args.epochs:g}"))
    out_dir = Path(args.out_dir).resolve() if args.out_dir else here / "runs" / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        log("[warn] CUDA requested but unavailable -> CPU")
        device = "cpu"
    if device.startswith("cuda"):
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
        except Exception:
            pass
        name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        log(f"[device] {device} | {name} | compute capability {cap[0]}.{cap[1]} | "
            f"torch {torch.__version__} cuda {torch.version.cuda}")
        free, total_gb = torch.cuda.mem_get_info()
        log(f"[device] VRAM/unified free {free/1e9:.1f} GB of {total_gb/1e9:.1f} GB")
    else:
        log(f"[device] {device} | torch {torch.__version__}")

    set_seed(args.seed)
    train, test, classes, y = load_data(data_dir)
    log(f"[data] {data_dir}")
    log(f"[data] train {train.shape} | test rows {0 if test is None else len(test)} | classes {len(classes)}")
    log(f"[data] label order: {classes}")

    groups = group_ids(train, args.group_encoding)
    if args.limit:
        keep_groups = np.unique(groups)[: max(2, args.limit // 18)]
        mask = np.isin(groups, keep_groups)
        train = train.loc[mask].reset_index(drop=True)
        y = y[mask]
        groups = group_ids(train, args.group_encoding)
        log(f"[smoke] limited to {len(train)} rows / {len(np.unique(groups))} prompt groups")

    n_splits = 5
    try:
        folds_all = make_folds(y, groups, n_splits, args.fold_seed)
    except ValueError as e:
        raise SystemExit(
            f"cannot build {n_splits} folds: {e}\n"
            f"hint: --limit keeps whole prompt groups ({len(np.unique(groups))} groups = {len(train)} rows); "
            f"use --limit 180 or more, or a smaller --folds set"
        )
    wanted = parse_int_list(args.folds)
    for f in wanted:
        if f >= len(folds_all):
            raise SystemExit(f"fold {f} not available (n_splits={n_splits})")

    tokenizer_path = args.tokenizer or args.model
    tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=bool(args.trust_remote_code))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    t0 = time.time()
    encodings = encode_texts(tok, train["text"].tolist(), args.max_len)
    lens = np.array([len(e["input_ids"]) for e in encodings])
    log(f"[tok] {type(tok).__name__} | tokens min/mean/max {lens.min()}/{lens.mean():.0f}/{lens.max()} "
        f"| truncated {(lens >= args.max_len).sum()} | {time.time()-t0:.1f}s")

    # --------------------------------------------------------------- train
    oof_logits = np.full((len(train), len(classes)), np.nan, dtype=np.float32)
    fold_rows, fold_metrics = [], []
    for f in wanted:
        tr_idx, va_idx = folds_all[f]
        fold_dir = out_dir / f"fold{f}"
        if args.resume and (fold_dir / "val_logits.npy").exists() and (fold_dir / "adapter" / "adapter_config.json").exists():
            vl = np.load(fold_dir / "val_logits.npy")
            vi = np.load(fold_dir / "val_idx.npy")
            oof_logits[vi] = vl
            fold_rows.append(vi)
            fold_metrics.append(json.load(open(fold_dir / "metrics.json")))
            log(f"[resume] fold {f} loaded from {fold_dir} "
                f"(balanced accuracy {fold_metrics[-1]['val_balanced_accuracy']:.4f})")
            continue
        vl, vi, m = train_fold(args, f, tr_idx, va_idx, encodings, y, classes, tok, device, out_dir)
        oof_logits[vi] = vl  # va_idx order, both produced in that order
        fold_rows.append(vi)
        fold_metrics.append(m)

    covered = np.where(~np.isnan(oof_logits[:, 0]))[0]
    if len(covered) == 0:
        raise SystemExit(f"no fold was trained (wanted {wanted}) — check --folds / --resume")
    oof = oof_logits.copy()
    probs = np.full_like(oof, np.nan)
    z = oof[covered] - oof[covered].max(axis=1, keepdims=True)
    p = np.exp(z)
    probs[covered] = p / p.sum(axis=1, keepdims=True)

    # --------------------------------------------------------------- calibrate
    y_cov = y[covered]
    lg = oof[covered]
    pred = lg.argmax(1)
    cv_acc = balanced_accuracy(y_cov, pred)
    temperature = fit_temperature(lg, y_cov)
    calib = {"temperature": temperature, "class_bias": [0.0] * len(classes), "use_class_bias": False,
             "classes": classes}
    bias_report = None
    if args.tune_class_bias and len(fold_rows) >= 2:
        # fold_rows hold row indices into train.csv; lg/y_cov are indexed 0..len(covered)
        pos = np.full(len(train), -1, dtype=int)
        pos[covered] = np.arange(len(covered))
        nested_rows = [pos[np.intersect1d(r, covered)] for r in fold_rows]
        nested = nested_bias_check(lg, y_cov, nested_rows)
        bias, fitted = fit_class_bias(lg, y_cov)
        gain = nested["mean"] - cv_acc
        log(f"[calib] offsets: nested {nested['mean']:.4f} vs plain {cv_acc:.4f} (gain {gain:+.4f}, "
            f"in-sample {fitted:.4f})")
        plain_per_fold = [balanced_accuracy(y_cov[r], lg[r].argmax(1)) for r in nested_rows]
        wins = int(sum(a > b for a, b in zip(nested["fold_scores"], plain_per_fold)))
        bias_report = {"nested": nested, "in_sample": fitted, "gain": gain,
                       "plain_per_fold": [round(v, 4) for v in plain_per_fold], "folds_improved": wins}
        keep = gain > 0.005 and wins >= max(3, len(plain_per_fold) - 2)
        if keep:
            calib["class_bias"] = [round(float(b), 4) for b in bias]
            calib["use_class_bias"] = True
            log(f"[calib] keeping class offsets (nested gain {gain:+.4f}, {wins}/{len(plain_per_fold)} folds improved)")
        else:
            log(f"[calib] dropping class offsets (nested gain {gain:+.4f}, {wins}/{len(plain_per_fold)} folds improved; "
                f"needs > +0.0050 and at least 3 folds)")

    cv_score = {
        "cv_balanced_accuracy": round(float(cv_acc), 4),
        "coverage": float(len(covered) / len(train)),
        "n_rows_scored": int(len(covered)),
        "folds_scored": [int(f) for f in wanted],
        "per_fold": [{"fold": int(m["fold"]), "balanced_accuracy": m["val_balanced_accuracy"],
                      "n_val": m["n_val"]} for m in fold_metrics],
        "per_fold_mean": round(float(np.mean([m["val_balanced_accuracy"] for m in fold_metrics])), 4),
        "per_fold_std": round(float(np.std([m["val_balanced_accuracy"] for m in fold_metrics])), 4),
        "per_class_recall": [round(v, 4) for v in per_class_recall(y_cov, pred, len(classes))],
        "classes": classes,
        "temperature": temperature,
        "class_bias": calib["class_bias"],
        "use_class_bias": calib["use_class_bias"],
        "bias_tuning": bias_report,
        "fold_seed": args.fold_seed,
        "group_encoding": args.group_encoding,
        "seed": args.seed,
        "n_train": int(len(train)),
        "n_classes": len(classes),
    }
    np.save(out_dir / "cv_logits_lora.npy", oof)
    np.save(out_dir / "cv_probs_lora.npy", probs)
    with open(out_dir / "cv_score.json", "w") as f:
        json.dump(cv_score, f, indent=1)
    with open(out_dir / "calib.json", "w") as f:
        json.dump(calib, f, indent=1)
    with open(out_dir / "folds.json", "w") as f:
        json.dump({"fold_seed": args.fold_seed, "n_splits": n_splits, "group_encoding": args.group_encoding,
                   "folds": {str(i): [int(x) for x in va] for i, (_, va) in enumerate(folds_all)}}, f)
    with open(out_dir / "run_config.json", "w") as f:
        cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
        cfg["device_used"] = device
        cfg["torch"] = __import__("torch").__version__
        cfg["elapsed_min"] = round((time.time() - t0) / 60, 1)
        json.dump(cfg, f, indent=1)

    log("\n================ cross-validation result ================")
    log(f"  balanced accuracy ({len(wanted)}-fold, {len(covered)}/{len(train)} rows): {cv_acc:.4f}")
    log(f"  per fold: {[m['val_balanced_accuracy'] for m in fold_metrics]}  "
        f"mean {cv_score['per_fold_mean']:.4f} +- {cv_score['per_fold_std']:.4f}")
    log(f"  temperature {temperature} | class offsets {'on' if calib['use_class_bias'] else 'off'}")
    log(f"  files: {out_dir}/cv_score.json, cv_probs_lora.npy")

    if not args.no_bundle:
        base_name = args.model if not args.dry_run else "tiny-random-qwen2"
        make_bundle(out_dir, classes, args, base_name, calib, args.kaggle_dataset_id,
                    resolve_dtype(args.dtype, device))

    if args.dry_run:
        # leave a loadable toy checkpoint so infer_kaggle.py can be exercised offline
        tiny_dir = out_dir / "_tiny_base"
        if not (tiny_dir / "config.json").exists():
            m, _ = build_model(args, tok, len(classes), "cpu", trainable=False)
            m.save_pretrained(tiny_dir)
            tok.save_pretrained(tiny_dir)
            log(f"[dry_run] toy base saved to {tiny_dir}")
    return cv_score


if __name__ == "__main__":
    main()

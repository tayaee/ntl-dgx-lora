#!/usr/bin/env python3
"""Name That LLM — Kaggle T4 inference with the 5 Qwen LoRA adapters.

Runs with internet OFF: everything (base checkpoint, adapters, test.csv) comes
from local Kaggle inputs.  Produces

    lora_test_probs.npy       (n_test, 18) float32, class order = classes.json
    lora_test_mean_logits.npy (n_test, 18) mean of the fold logits, before blending
    submission.parquet        id, model   (competition schema)
    infer_summary.json        timings, fold agreement, predicted distribution
    fold_probs/fold{k}.npy    per-fold probabilities (for diagnostics / blending)

Use:
    python infer_kaggle.py \
        --base_model_dir /kaggle/input/ntl-qwen25-3b-hf \
        --bundle_dir     /kaggle/input/ntl-qwen-lora-adapters \
        --test_csv       /kaggle/input/name-that-llm/test.csv \
        --out_dir        /kaggle/working

Blend with another member's probabilities (e.g. the DeBERTa ensemble saved as
n x 18 in the same sorted class order):
    --blend_with /kaggle/input/ntl-deberta-probs/blend_test_probs.npy --blend_weight 0.6
(--blend_weight is the weight of THIS model's probabilities.)
"""
from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


def log(*a):
    print(*a, flush=True)


def parse_args(argv=None):
    import sys

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="infer_config.json",
                   help="optional JSON with default values (Kaggle kernels cannot pass CLI args)")
    p.add_argument("--base_model_dir", default=None,
                   help="local path to the Qwen checkpoint (default: auto-detect under /kaggle/input)")
    p.add_argument("--bundle_dir", default=None,
                   help="folder produced by train_dgx.py (default: auto-detect under /kaggle/input)")
    p.add_argument("--input_root", default="/kaggle/input", help="where to look when the two paths are omitted")
    p.add_argument("--test_csv", default="/kaggle/input/name-that-llm/test.csv")
    p.add_argument("--sample_sub", default=None,
                   help="optional sample_submission file used to check ids/order")
    p.add_argument("--out_dir", default="/kaggle/working")
    p.add_argument("--folds", default="all", help="all | 0,1,2")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_len", type=int, default=0, help="0 = take from bundle base_model.json (512)")
    p.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--attn", default="sdpa")
    p.add_argument("--blend_with", default=None, help="npy, (n_test, 18) probabilities")
    p.add_argument("--blend_weight", type=float, default=0.5, help="weight of THIS model in the blend")
    p.add_argument("--blend_space", default="linear", choices=["linear", "log"],
                   help="linear = mix probabilities, log = mix log-probabilities (what the DeBERTa ensemble uses)")
    p.add_argument("--use_calib", type=int, default=1, help="apply temperature / class offsets from calib.json")
    p.add_argument("--save_fold_probs", type=int, default=1)
    p.add_argument("--use_bias", type=int, default=-1, help="override: 1 apply class offsets, 0 never")
    p.add_argument("--limit", type=int, default=0, help="debug: only the first N test rows")
    argv = sys.argv[1:] if argv is None else list(argv)
    cfg_path = Path(argv[argv.index("--config") + 1]) if "--config" in argv else Path("infer_config.json")
    if cfg_path.exists():
        cfg = json.load(open(cfg_path))
        cfg.pop("config", None)
        p.set_defaults(**cfg)
        log(f"[config] defaults from {cfg_path}")
    return p.parse_args(argv)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def torch_dtype(name: str):
    import torch

    return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[name]


def build_batches(lengths: np.ndarray, batch_size: int):
    """Group rows of similar length so T4 spends less time on padding."""
    order = np.argsort(lengths, kind="stable")
    batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    # sort batches so the long ones (slow) start first
    batches.sort(key=lambda b: -int(lengths[b].max()))
    return batches


def find_base_model(root: str):
    """Locate the Qwen checkpoint inside the Kaggle inputs (config.json + tokenizer)."""
    cands = []
    root_p = Path(root)
    if not root_p.exists():
        return []
    for cfg in sorted(root_p.rglob("config.json")):
        d = cfg.parent
        if not ((d / "tokenizer_config.json").exists() or (d / "tokenizer.json").exists()):
            continue
        try:
            meta = json.load(open(cfg))
        except Exception:
            continue
        arch = " ".join(meta.get("architectures") or [])
        if "CausalLM" in arch or "SequenceClassification" in arch:
            cands.append(d)
    # prefer a Qwen checkpoint, then the shortest path (a mounted dataset folder)
    cands.sort(key=lambda p: ("qwen" not in str(p).lower(), len(str(p))))
    return cands


def find_bundle(root: str):
    root_p = Path(root)
    if not root_p.exists():
        return []
    return sorted({p.parent for p in root_p.rglob("classes.json")
                   if (p.parent / "adapters").is_dir() or (p.parent / "calib.json").exists()})


def main(argv=None):
    args = parse_args(argv)
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
    from peft import PeftModel

    t_start = time.time()
    if args.bundle_dir is None:
        found = find_bundle(args.input_root)
        if not found:
            raise SystemExit(f"no adapter bundle found under {args.input_root}; pass --bundle_dir")
        args.bundle_dir = str(found[0])
        log(f"[auto] bundle_dir = {args.bundle_dir}")
    if args.base_model_dir is None:
        found = find_base_model(args.input_root)
        if not found:
            raise SystemExit(f"no checkpoint found under {args.input_root}; pass --base_model_dir")
        args.base_model_dir = str(found[0])
        log(f"[auto] base_model_dir = {args.base_model_dir}")
        log(f"[auto] other candidates: {[str(p) for p in found[1:4]]}")
    bundle = Path(args.bundle_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_dir = Path(args.base_model_dir)

    classes = json.load(open(bundle / "classes.json"))
    n_classes = len(classes)
    calib = json.load(open(bundle / "calib.json")) if (bundle / "calib.json").exists() else {}
    meta = json.load(open(bundle / "base_model.json")) if (bundle / "base_model.json").exists() else {}
    max_len = args.max_len or int(meta.get("max_len", 512))
    adapter_dirs = sorted(bundle.glob("adapters/fold*"), key=lambda p: int(p.name.replace("fold", "")))
    if args.folds != "all":
        wanted = {int(x) for x in args.folds.replace(" ", "").split(",") if x}
        adapter_dirs = [d for d in adapter_dirs if int(d.name.replace("fold", "")) in wanted]
    if not adapter_dirs:
        raise SystemExit(f"no adapters found under {bundle}/adapters")

    test = pd.read_csv(args.test_csv)
    missing = [c for c in ("id", "text") if c not in test.columns]
    if missing:
        raise SystemExit(f"{args.test_csv} is missing column(s) {missing}; found {list(test.columns)}")
    if args.sample_sub is None:
        cand = Path(args.test_csv).parent / "sample_submission.parquet"
        if cand.exists():
            args.sample_sub = str(cand)
            log(f"[data] using {cand} for the id check")
    if args.limit:
        test = test.head(args.limit).reset_index(drop=True)
    log(f"[data] test {test.shape} from {args.test_csv}")
    log(f"[bundle] {bundle} | adapters {[d.name for d in adapter_dirs]} | max_len {max_len}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        log("[warn] no GPU visible — running on CPU (works, but slow)")
    else:
        log(f"[device] {torch.cuda.get_device_name(0)} | torch {torch.__version__} cuda {torch.version.cuda}")

    tok = AutoTokenizer.from_pretrained(str(base_dir))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    cfg = AutoConfig.from_pretrained(str(base_dir))
    cfg.num_labels = n_classes
    cfg.pad_token_id = tok.pad_token_id
    cfg.use_cache = False
    dtype = torch_dtype(args.dtype)
    try:
        base = AutoModelForSequenceClassification.from_pretrained(
            str(base_dir), dtype=dtype, config=cfg, attn_implementation=args.attn,
            ignore_mismatched_sizes=True)
    except TypeError:
        base = AutoModelForSequenceClassification.from_pretrained(
            str(base_dir), torch_dtype=dtype, config=cfg, attn_implementation=args.attn,
            ignore_mismatched_sizes=True)
    base = base.to(device).eval()
    first_name = adapter_dirs[0].name
    try:
        model = PeftModel.from_pretrained(base, str(adapter_dirs[0]), adapter_name=first_name,
                                          is_trainable=False)
    except TypeError:  # older peft: the first adapter is always called "default"
        model = PeftModel.from_pretrained(base, str(adapter_dirs[0]), is_trainable=False)
        first_name = model.active_adapter
    loaded_names = [first_name]
    for d in adapter_dirs[1:]:
        model.load_adapter(str(d), adapter_name=d.name, is_trainable=False)
        loaded_names.append(d.name)
    log(f"[model] loaded {len(loaded_names)} adapter(s): {loaded_names}")

    texts = test["text"].fillna("").astype(str).tolist()
    t0 = time.time()
    enc = [tok(t, truncation=True, max_length=max_len, add_special_tokens=True) for t in texts]
    lengths = np.array([len(e["input_ids"]) for e in enc])
    log(f"[tok] {len(texts)} rows | tokens mean {lengths.mean():.0f} max {lengths.max()} "
        f"| truncated {(lengths >= max_len).sum()} | {time.time()-t0:.1f}s")

    batches = build_batches(lengths, args.batch_size)
    mean_logits = np.zeros((len(texts), n_classes), dtype=np.float32)
    probs_sum = np.zeros((len(texts), n_classes), dtype=np.float64)
    temperature = float(calib.get("temperature", 1.0)) or 1.0
    fold_logits, fold_scores, timing = [], [], []
    with torch.inference_mode():
        for d, aname in zip(adapter_dirs, loaded_names):
            t1 = time.time()
            model.set_adapter(aname)
            logits = np.zeros_like(mean_logits)
            for bi, idx in enumerate(batches):
                mx = int(lengths[idx].max())
                input_ids = torch.zeros((len(idx), mx), dtype=torch.long)
                attn = torch.zeros((len(idx), mx), dtype=torch.long)
                for j, i in enumerate(idx):
                    ids = enc[i]["input_ids"]
                    input_ids[j, :len(ids)] = torch.tensor(ids, dtype=torch.long)
                    attn[j, :len(ids)] = 1
                out = model(input_ids=input_ids.to(device, non_blocking=True),
                            attention_mask=attn.to(device, non_blocking=True)).logits
                logits[idx] = out.float().cpu().numpy()
                if bi % 50 == 0:
                    log(f"  {d.name} {bi+1}/{len(batches)} batches ({(bi+1)/max(1e-9, time.time()-t1):.1f}/s)")
            fold_logits.append(logits)
            sorted_l = np.sort(logits, axis=1)
            fold_scores.append(float(np.mean(sorted_l[:, -1] - sorted_l[:, -2])))
            mean_logits += logits
            probs_sum += softmax(logits / temperature).astype(np.float64)
            timing.append(round(time.time() - t1, 1))
            log(f"[fold] {d.name} done in {timing[-1]}s")
    mean_logits /= len(adapter_dirs)
    probs = (probs_sum / len(adapter_dirs)).astype(np.float32)

    # temperature is fitted on cross-validation in train_dgx.py; class offsets are
    # only kept there when a nested check showed they help on unseen prompts
    bias = np.asarray(calib.get("class_bias", [0.0] * n_classes), dtype=np.float64)
    use_bias = bool(calib.get("use_class_bias", False)) and len(bias) == n_classes
    if args.use_calib and args.use_bias in (0, 1):
        use_bias = bool(args.use_bias)
    log(f"[calib] temperature {temperature} | class offsets {'on' if use_bias else 'off'}")

    if args.blend_with:
        other = np.load(args.blend_with).astype(np.float64)
        if other.shape != probs.shape:
            raise SystemExit(f"blend_with shape {other.shape} != {probs.shape}")
        w = float(args.blend_weight)
        if args.blend_space == "log":
            mixed = w * np.log(np.maximum(probs, 1e-12)) + (1.0 - w) * np.log(np.maximum(other, 1e-12))
            probs = softmax(mixed)
        else:
            probs = (w * probs + (1.0 - w) * other).astype(np.float32)
            probs /= probs.sum(axis=1, keepdims=True)
        log(f"[blend] {w:.2f} * lora + {1-w:.2f} * {args.blend_with} ({args.blend_space} space)")

    if use_bias:
        pred = (np.log(np.maximum(probs, 1e-12)) + bias[None, :]).argmax(1)
    else:
        pred = probs.argmax(1)
    pred_model = [classes[i] for i in pred]

    np.save(out_dir / "lora_test_probs.npy", probs.astype(np.float32))
    np.save(out_dir / "lora_test_mean_logits.npy", mean_logits.astype(np.float32))
    if args.save_fold_probs:
        (out_dir / "fold_probs").mkdir(exist_ok=True)
        for d, lg in zip(adapter_dirs, fold_logits):
            np.save(out_dir / "fold_probs" / f"{d.name}.npy", softmax(lg / temperature).astype(np.float32))

    sub_path = out_dir / "submission.parquet"
    sub = pd.DataFrame({"id": test["id"].astype(str), "model": pred_model})
    sub.to_parquet(sub_path, index=False)
    log(f"[submit] {sub_path} ({len(sub)} rows)")

    # ---------------------------------------------------------------- sanity
    checks = {}
    if args.sample_sub and Path(args.sample_sub).exists():
        ss = pd.read_parquet(args.sample_sub) if str(args.sample_sub).endswith(".parquet") else pd.read_csv(args.sample_sub)
        checks["sample_sub_rows"] = int(len(ss))
        checks["same_ids_in_order"] = bool(len(ss) == len(sub) and (ss["id"].astype(str).values == sub["id"].values).all())
        checks["same_id_set"] = bool(set(ss["id"].astype(str)) == set(sub["id"].astype(str)))
        log(f"[check] sample_submission rows {len(ss)} | ids identical {checks['same_ids_in_order']} "
            f"| id set identical {checks['same_id_set']}")
    checks.update({
        "rows": int(len(sub)),
        "nan_probs": int(np.isnan(probs).sum()),
        "unknown_labels": int(sum(p not in classes for p in set(pred_model))),
        "distinct_predicted_classes": int(len(set(pred_model))),
        "mean_max_prob": float(np.mean(probs.max(axis=1))),
        "fold_top_margin": [round(s, 4) for s in fold_scores],
        "fold_agreement": None,
    })
    if len(fold_logits) > 1:
        fa = np.mean([np.mean(fold_logits[i].argmax(1) == fold_logits[i + 1].argmax(1))
                      for i in range(len(fold_logits) - 1)])
        checks["fold_agreement"] = float(fa)
        log(f"[check] adjacent-fold agreement {fa:.4f} (how much the 5 folds differ)")
    dist = pd.Series(pred_model).value_counts().reindex(classes).fillna(0).astype(int)
    log("[check] predicted class distribution:")
    for c, v in dist.items():
        log(f"    {c:26s} {v:5d}  ({v/max(1,len(sub))*100:5.1f}%)")
    summary = {
        "n_test": int(len(sub)),
        "n_adapters": len(adapter_dirs),
        "adapters": [d.name for d in adapter_dirs],
        "max_len": max_len,
        "dtype": args.dtype,
        "batch_size": args.batch_size,
        "temperature": temperature,
        "use_class_bias": bool(use_bias),
        "blend_with": args.blend_with,
        "blend_weight": args.blend_weight if args.blend_with else None,
        "blend_space": args.blend_space if args.blend_with else None,
        "fold_seconds": timing,
        "elapsed_min": round((time.time() - t_start) / 60, 1),
        "checks": checks,
        "predicted_distribution": {k: int(v) for k, v in dist.items()},
    }
    with open(out_dir / "infer_summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    log(f"[done] {time.time()-t_start:.0f}s total -> {out_dir}/submission.parquet, lora_test_probs.npy")
    return checks


if __name__ == "__main__":
    main()

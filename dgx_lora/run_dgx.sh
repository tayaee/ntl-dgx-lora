#!/usr/bin/env bash
# One-command Qwen LoRA pipeline for Name That LLM on a DGX Spark (GB10).
#
#   ./run_dgx.sh                      # venv + deps check, 5 folds, print CV, build Kaggle bundle
#   ./run_dgx.sh --model Qwen/Qwen2.5-7B-Instruct
#   ./run_dgx.sh --quick              # 1 fold, 1 epoch, 180 rows (wiring check, ~3 min)
#   ./run_dgx.sh --dry                # random 2-layer model: full train+infer smoke test, no 3B download
#   ./run_dgx.sh --setup-only         # only create the venv and verify the environment
#
# Any setting can also be given as an environment variable, e.g.
#   EPOCHS=4 LR=8e-5 ./run_dgx.sh
#   TORCH_INDEX=https://download.pytorch.org/whl/cu130 ./run_dgx.sh     # GB10 / Blackwell wheels
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${MODEL:-Qwen/Qwen2.5-3B}"
OUT="${OUT:-}"
DATA_DIR="${DATA_DIR:-../data}"
EPOCHS="${EPOCHS:-3}"
LR="${LR:-1e-4}"
BS="${BS:-8}"
ACCUM="${ACCUM:-2}"
MAX_LEN="${MAX_LEN:-512}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
FOLDS="${FOLDS:-0,1,2,3,4}"
VENV="${VENV:-.venv}"
TORCH_INDEX="${TORCH_INDEX:-}"
KAGGLE_DATASET_ID="${KAGGLE_DATASET_ID:-soonkiji/ntl-qwen-lora-adapters}"
SKIP_INSTALL="${SKIP_INSTALL:-0}"
EXTRA="${EXTRA:-}"

QUICK=0; DRY=0; SYSTEM_PY=0; SETUP_ONLY=0

usage() {
  sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --lr) LR="$2"; shift 2 ;;
    --batch-size) BS="$2"; shift 2 ;;
    --folds) FOLDS="$2"; shift 2 ;;
    --quick) QUICK=1; shift ;;
    --dry) DRY=1; shift ;;
    --system) SYSTEM_PY=1; shift ;;
    --setup-only) SETUP_ONLY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage; exit 1 ;;
  esac
done

TAG="${MODEL##*/}"
TAG="${TAG//./}"
OUT="${OUT:-runs/${TAG}_r${LORA_R}_ep${EPOCHS}}"

say() { printf '\n\033[1m== %s ==\033[0m\n' "$*"; }

# ------------------------------------------------------------------ 0. sanity
say "0/5 host check"
uname -srm || true
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "!! nvidia-smi not found — install the NVIDIA driver / CUDA toolkit first."
  echo "   (DGX Spark ships with CUDA; if this is a container, pass --gpus all.)"
else
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
fi
python3 -c 'import sys; assert sys.version_info >= (3, 10), sys.version; print("python", sys.version.split()[0])'

# ------------------------------------------------------------------ 1. venv
PY=python3
if [[ "$SYSTEM_PY" -eq 0 ]]; then
  say "1/5 python environment"
  if [[ ! -x "$VENV/bin/python" ]]; then
    echo "creating venv at $VENV"
    python3 -m venv "$VENV"
  fi
  PY="$VENV/bin/python"
  "$PY" -m pip install --quiet --upgrade pip wheel
fi

# ------------------------------------------------------------------ 2. deps
say "2/5 dependencies"
NEED_INSTALL=1
if [[ "$SKIP_INSTALL" == "1" ]]; then
  NEED_INSTALL=0
  echo "SKIP_INSTALL=1 -> not touching packages"
elif "$PY" - <<'EOF' >/dev/null 2>&1
import torch, transformers, peft, sklearn, pandas, pyarrow, accelerate
assert torch.__version__.split(".")[0] >= "2"
EOF
then
  NEED_INSTALL=0
  echo "torch/transformers/peft/accelerate/scikit-learn already importable"
fi
if [[ "$NEED_INSTALL" -eq 1 ]]; then
  if [[ -n "$TORCH_INDEX" ]]; then
    echo "installing torch from $TORCH_INDEX"
    "$PY" -m pip install --quiet torch --index-url "$TORCH_INDEX"
  else
    echo "installing torch (set TORCH_INDEX=https://download.pytorch.org/whl/cu130 for Blackwell GB10 wheels)"
    "$PY" -m pip install --quiet torch
  fi
  "$PY" -m pip install --quiet "transformers>=4.48" "peft>=0.14" "accelerate>=1.0" \
      "scikit-learn>=1.4" "pandas>=2.1" "numpy>=1.26" "safetensors>=0.4" "pyarrow>=15"
fi

say "3/5 torch / GPU report"
"$PY" - <<'EOF'
import torch
print("torch", torch.__version__, "| cuda build", torch.version.cuda, "| cuda available", torch.cuda.is_available())
if torch.cuda.is_available():
    cap = torch.cuda.get_device_capability(0)
    free, total = torch.cuda.mem_get_info()
    print("gpu", torch.cuda.get_device_name(0), "| sm_%d%d" % cap, "| bf16", torch.cuda.is_bf16_supported(),
          "| free %.1f GB / %.1f GB" % (free / 1e9, total / 1e9))
    if cap[0] < 8:
        print("!! pre-Ampere GPU: bf16 unavailable, the script falls back to fp16")
else:
    print("!! no CUDA device: training would run on CPU (fine for --dry, far too slow for 3B)")
EOF

# ------------------------------------------------------------------ 3. code/data checks
say "4/5 code and data checks"
"$PY" - <<'EOF'
import ast, json, sys
for f in ("train_dgx.py", "infer_kaggle.py", "blend_probe.py"):
    try:
        ast.parse(open(f).read())
        print("syntax ok:", f)
    except FileNotFoundError:
        print("missing:", f); sys.exit(1)
EOF
"$PY" - "$DATA_DIR" <<'EOF'
import sys, pandas as pd, numpy as np
d = sys.argv[1]
tr = pd.read_csv(f"{d}/train.csv")
classes = sorted(tr["model"].unique())
print("train", tr.shape, "| prompts", tr.prompt_id.nunique(), "| classes", len(classes))
assert len(classes) == 18, classes
assert len(tr) == 2699, len(tr)
print("label order:", classes)
EOF

if [[ "$DRY" -eq 1 ]]; then
  say "dry run: random 2-layer model, 2 folds x 1 epoch, then Kaggle inference on data/test.csv"
  "$PY" train_dgx.py --dry_run --model "$MODEL" --data_dir "$DATA_DIR" --out_dir "$OUT" --device cpu
  "$PY" infer_kaggle.py --base_model_dir "$OUT/_tiny_base" --bundle_dir "$OUT/kaggle_adapter_bundle" \
      --test_csv "$DATA_DIR/test.csv" --out_dir "$OUT/infer_dry" --dtype fp32 --batch_size 2
  echo "dry run artifacts: $OUT/cv_score.json, $OUT/kaggle_adapter_bundle/, $OUT/infer_dry/submission.parquet"
  exit 0
fi

if [[ "$SETUP_ONLY" -eq 1 ]]; then
  mkdir -p kaggle_infer && cp infer_kaggle.py kaggle_infer/main.py
  echo "kaggle_infer/main.py refreshed from infer_kaggle.py"
  say "setup only: environment ready (rerun without --setup-only to train)"
  exit 0
fi

# ------------------------------------------------------------------ 4. train
ARGS=(--model "$MODEL" --data_dir "$DATA_DIR" --out_dir "$OUT" --folds "$FOLDS"
      --epochs "$EPOCHS" --lr "$LR" --batch_size "$BS" --grad_accum "$ACCUM"
      --max_len "$MAX_LEN" --lora_r "$LORA_R" --lora_alpha "$LORA_ALPHA"
      --kaggle_dataset_id "$KAGGLE_DATASET_ID" --resume)
if [[ "$QUICK" -eq 1 ]]; then
  ARGS=(--model "$MODEL" --data_dir "$DATA_DIR" --out_dir "$OUT" --folds 0 --epochs 1 --limit 180
        --lr "$LR" --batch_size "$BS" --grad_accum "$ACCUM" --max_len 512 --lora_r "$LORA_R")
fi
# shellcheck disable=SC2206
[[ -n "$EXTRA" ]] && ARGS+=($EXTRA)

say "5/5 training ($MODEL)"
echo "python $PY train_dgx.py ${ARGS[*]}"
"$PY" train_dgx.py "${ARGS[@]}"

# ------------------------------------------------------------------ 5. report + package
say "cross-validation result"
"$PY" - "$OUT/cv_score.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"balanced accuracy (5-fold): {d['cv_balanced_accuracy']:.4f}   "
      f"[{d['per_fold_mean']:.4f} +- {d['per_fold_std']:.4f}, {d['n_rows_scored']} rows]")
print("per fold:", [f["balanced_accuracy"] for f in d["per_fold"]])
print("temperature:", d["temperature"], "| class offsets:", "on" if d["use_class_bias"] else "off")
EOF

BUNDLE="$OUT/kaggle_adapter_bundle"
du -sh "$BUNDLE" 2>/dev/null || true
mkdir -p kaggle_infer && cp infer_kaggle.py kaggle_infer/main.py
say "next: put the adapters on Kaggle"
cat <<EOF
1) Private dataset with the 5 adapters (adapters are ~100-250 MB total):
     kaggle datasets create -p $BUNDLE --dir-mode tar
     # update later: kaggle datasets version -p $BUNDLE -m "folds v2" --dir-mode tar

2) Private dataset with the base checkpoint (internet needed here, not on Kaggle):
     huggingface-cli download $MODEL --local-dir kaggle_base_${TAG}
     # write dataset-metadata.json there (see README 2-(2)), then:
     kaggle datasets create -p kaggle_base_${TAG} --dir-mode tar

3) Run dgx_lora/kaggle_infer/ as a Kaggle script kernel (T4, internet OFF):
     kaggle kernels push -p dgx_lora/kaggle_infer

4) Optional: find the blend weight against the existing DeBERTa ensemble
     python blend_probe.py --lora_cv $OUT/cv_probs_lora.npy \\
         --other_cv existing/deberta_v12_cv_probs.npy --data_dir $DATA_DIR
EOF

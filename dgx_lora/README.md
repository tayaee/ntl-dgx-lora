# DGX Spark에서 Qwen LoRA 학습 → Kaggle T4 추론

`Name That LLM` 18클래스 분류를 **Qwen2.5 LoRA**로 학습해 Kaggle T4(인터넷 OFF)에서 제출까지
가는 파이프라인입니다. 문서 한 개만 보고 모델을 맞히는 구조라, 숨은 테스트의 프롬프트 구성이
학습과 달라져도(모델별 행 수가 달라져도) 무너지지 않습니다. 기존 파이프라인이 쓰던
프롬프트 그룹 평균 잔차는 쓰지 않습니다.

## 파일

| 파일 | 역할 |
|---|---|
| `train_dgx.py` | 5-겹 교차검증 LoRA 학습. `--model`/`--folds`/`--epochs`/`--lr`/`--batch_size`/`--max_len` 지원, 어댑터·교차검증 확률·점수·캘리브레이션·Kaggle 업로드 번들까지 생성 |
| `run_dgx.sh` | 한 줄 실행 스크립트(venv·의존성 확인 → 학습 → 점수 출력 → 번들 패키징 안내) |
| `infer_kaggle.py` | Kaggle T4, 인터넷 OFF 추론. 5개 어댑터 평균 → `submission.parquet` |
| `blend_probe.py` | 기존 DeBERTa 앙상블과 섞을 때 쓸 가중치를 교차검증으로 탐색 |
| `existing/deberta_v12_cv_probs.npy` | 현재 최고 앙상블(버전 4, Public LB 0.455)의 **교차검증 확률** 2,699×18. 로컬 `kaggle_deberta/v9dev_run/`의 멤버별 확률 파일 12개를 저장된 가중치로 로그 공간 혼합해 재구성(교차검증 점수 0.5964) |
| `kaggle_infer/` | Kaggle 스크립트 커널 템플릿(`kernel-metadata.json`). `main.py`는 `run_dgx.sh`가 `infer_kaggle.py`를 복사해 만듭니다 |
| `VERIFY.md` | 로컬에서 실제로 돌려 확인한 항목과 라이브러리 버전, GPU가 없어 확인 못 한 것 |

## 기본 설정

| 항목 | 값 | 이유 |
|---|---|---|
| 베이스 모델 | `Qwen/Qwen2.5-3B` (`--model`로 교체 가능) | 128GB 통합 메모리에서 bf16 LoRA로 여유. T4 fp16 추론도 6.2GB로 안전 |
| 길이 | `max_len=512` | 학습 문서는 Qwen 토크나이저 기준 44~381토큰 → 잘림 0건 |
| LoRA | `r=16, alpha=32, dropout=0.05, target=all-linear` | 어댑터 5개 합계 3B 약 300MB, 7B 약 400MB(1GB 이내) |
| 헤드 | `score` (18-way)를 `modules_to_save`로 어댑터에 포함 | Kaggle에서 별도 헤드 파일 불필요 |
| 학습 | 3 epoch, lr 1e-4, bs 8 × accum 2, cosine + 5% warmup, label smoothing 0.05 | 2,699행·18클래스에 맞춘 보수적 설정(과적합 방지) |
| 클래스 가중 | 기본 `none` (학습 데이터는 클래스당 150행으로 균형) | 필요 시 `--class_weight sqrt` |
| 검증 | `StratifiedGroupKFold(5)`, `prompt_id` 그룹, fold seed 0 | DeBERTa v7~v12와 **완전히 같은 폴드**(등장 순서 인코딩) → 교차검증 확률을 행 단위로 섞을 수 있음 |
| 지표 | Balanced Accuracy (대회 지표) | 폴드마다 epoch별로 기록 |

## 1. DGX Spark에서 학습

```bash
cd competitions/name-that-llm/dgx_lora

# (권장) Blackwell용 PyTorch 휠 지정 — 드라이버가 CUDA 13이면 cu130
TORCH_INDEX=https://download.pytorch.org/whl/cu130 ./run_dgx.sh

# 또는 이미 torch가 설치된 환경이라면
SKIP_INSTALL=1 ./run_dgx.sh
```

처음 실행하면 `.venv`를 만들고 torch/transformers/peft/accelerate/scikit-learn을 설치합니다.
`--system`을 주면 venv를 만들지 않고 시스템 파이썬을 씁니다.

유용한 변형:

```bash
./run_dgx.sh --dry                 # 랜덤 2층 모델로 학습+추론 전 과정 점검(3B 다운로드 없음, CPU 가능)
./run_dgx.sh --quick               # 1폴드·1에폭·180행으로 배선 확인
./run_dgx.sh --model Qwen/Qwen2.5-7B-Instruct
EPOCHS=4 LR=8e-5 LORA_R=32 ./run_dgx.sh
FOLDS=0,1 ./run_dgx.sh             # 폴드 2개만 먼저
./run_dgx.sh --setup-only          # 환경만 점검
```

예상 소요(3B, 128GB 통합 메모리): 폴드당 8~12분 → 5폴드 45~60분(추정). 7B는 약 2배.
`--resume`이 기본으로 켜져 있어 중간에 끊겨도 끝난 폴드는 다시 학습하지 않습니다.

결과는 `runs/qwen25-3B_r16_ep3/`에 남습니다.

| 출력 | 내용 |
|---|---|
| `cv_score.json` | `cv_balanced_accuracy`(5겹 교차검증 Balanced Accuracy), 폴드별 점수·표준편차, 클래스별 재현율, 온도, 클래스 오프셋 사용 여부 |
| `cv_probs_lora.npy` | 2,699×18 교차검증 확률(클래스 순서 = `sorted(train.model.unique())`) |
| `fold{0..4}/adapter/` | PEFT 어댑터 + 18-way 헤드 |
| `calib.json` | 추론에 적용할 온도·클래스 오프셋 |
| `kaggle_adapter_bundle/` | Kaggle 비공개 데이터셋으로 올릴 폴더 |

## 2. Kaggle에 올리기

**(1) 어댑터 데이터셋**

```bash
kaggle datasets create -p runs/qwen25-3B_r16_ep3/kaggle_adapter_bundle --dir-mode tar
# 이후 갱신: kaggle datasets version -p ... -m "folds v2" --dir-mode tar
```

`dataset-metadata.json`의 `id`는 `KAGGLE_DATASET_ID=soonkiji/ntl-qwen-lora-adapters`로 미리 채워져 있습니다.

**(2) 베이스 체크포인트 데이터셋** (DGX에서 한 번만, 인터넷 필요)

```bash
huggingface-cli download Qwen/Qwen2.5-3B --local-dir kaggle_base_qwen25-3B
python train_dgx.py --prepare_base_dataset kaggle_base_qwen25-3B --model Qwen/Qwen2.5-3B \
    --kaggle_base_id soonkiji/ntl-qwen25-3b-hf
kaggle datasets create -p kaggle_base_qwen25-3B --dir-mode tar
```

**(3) 추론 커널**

```bash
./run_dgx.sh --setup-only        # kaggle_infer/main.py를 infer_kaggle.py에서 최신으로 복사
# kernel-metadata.json의 dataset_sources 두 줄을 실제 데이터셋 slug로 맞춘 뒤
kaggle kernels push -p kaggle_infer
```

커널은 T4·인터넷 OFF로 돌고 `/kaggle/working`에 `submission.parquet`, `lora_test_probs.npy`,
`infer_summary.json`(클래스 분포·폴드 일치율·검증 결과)을 남깁니다. 4,000행 기준 5폴드 추론에
약 30~50분이 걸립니다(추정, T4·bs 8·길이 정렬 배치).

경로는 인자 없이도 자동 탐색합니다(`/kaggle/input`에서 `classes.json`+`adapters/`가 있는 폴더와
`config.json`+토크나이저가 있는 체크포인트). 다른 데이터셋이 함께 붙어 있으면
`kaggle_infer/infer_config.example.json`을 `infer_config.json`으로 복사해 값을 고정하세요.
Kaggle 스크립트 커널은 명령줄 인자를 받지 않으므로, 이 파일이 실행 옵션을 지정하는 방법입니다.

```json
{"base_model_dir": "/kaggle/input/ntl-qwen25-3b-hf",
 "bundle_dir": "/kaggle/input/ntl-qwen-lora-adapters",
 "blend_with": "/kaggle/input/ntl-deberta-probs/deberta_test_probs.npy",
 "blend_weight": 0.4, "blend_space": "log", "batch_size": 8}
```

## 3. 기존 DeBERTa 앙상블과 섞기

LoRA 단독 점수보다 **기존 앙상블과의 혼합**이 리더보드를 올릴 가능성이 큽니다. 가중치는
교차검증으로 정합니다.

```bash
python blend_probe.py --lora_cv runs/qwen25-3B_r16_ep3/cv_probs_lora.npy \
    --other_cv existing/deberta_v12_cv_probs.npy --data_dir ../data
# -> blend_recommendation.json 에 최적 w, 스윕 표, 단독 점수 기록
```

실전에서는 Kaggle에서 두 확률을 같은 행 순서로 만들어야 합니다.

1. 기존 DeBERTa 커널이 테스트 확률을 저장하도록 한 줄 추가(`np.save("deberta_test_probs.npy", blend_probs)`)한 뒤
   그 출력을 비공개 데이터셋으로 올립니다.
2. `infer_kaggle.py`에 `--blend_with /kaggle/input/<그 데이터셋>/deberta_test_probs.npy --blend_weight <w> --blend_space log`를 넘깁니다.
   (`--blend_space log`는 기존 앙상블이 쓰는 로그 공간 혼합과 같은 방식입니다.)

## 4. 문제 해결

| 증상 | 해결 |
|---|---|
| `sm_121`/`no kernel image` 오류 | Blackwell용 휠 필요: `TORCH_INDEX=https://download.pytorch.org/whl/cu130` |
| `torch_dtype` / `dtype` 인자 오류 | 스크립트가 두 API를 모두 시도합니다. 그래도 실패하면 transformers 버전을 출력해 알려주세요 |
| T4 OOM | `--batch_size 4`, `--max_len 384`(학습 최대 381토큰) |
| 학습이 너무 느림 | `--grad_ckpt 1`은 끄고(기본 auto), `--batch_size 16 --grad_accum 1` |
| 점수가 낮음(0.3대) | 3B는 문체 지문에 약할 수 있습니다. `--model Qwen/Qwen2.5-7B-Instruct`, `--epochs 4`, `--lora_r 32`를 시도하고, 반드시 기존 앙상블과 섞어 제출하세요 |
| Kaggle에서 인터넷 오류 | 모든 경로를 `/kaggle/input/...` 로컬 경로로 지정(스크립트 기본값이 그렇습니다) |

## 5. 다음 실험(선택)

- **프롬프트 그룹 대조 손실**: 같은 프롬프트의 18개 문서를 한 배치에 넣고 “자기 자신과 더 가깝게” 학습하면
  주제 성분을 지우는 효과가 있습니다. 추론에는 형제 문서가 필요 없으므로 규칙에 어긋나지 않습니다.
- **계열→모델 2단계 헤드**: gemini flash 3종, gpt-5.6 sol/terra/luna 같은 계열 내 혼동이 남은 병목입니다.
- **7B + 긴 학습 후 병합 fp16**: 단독 점수가 0.55를 넘으면 어댑터 대신 병합 가중치(6GB×1)도 선택지입니다.

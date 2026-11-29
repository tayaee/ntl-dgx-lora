# 검증 기록 (2026-11-28, /workspace 로컬 · GPU 없음)

DGX Spark로 넘기기 전에 이 환경에서 확인한 것들. 재현 명령은 아래 그대로입니다.

## 확인 항목

| 항목 | 방법 | 결과 |
|---|---|---|
| 문법·AST | `python -m py_compile train_dgx.py infer_kaggle.py blend_probe.py kaggle_infer/main.py` | 통과 |
| 정적 검사 | `ruff check --select F,E9 .` | 통과(미사용 import·정의되지 않은 이름 없음) |
| 셸 문법 | `bash -n run_dgx.sh` | 통과 |
| 데이터 로딩 | `load_data()` | train (2699, 4), test 3행, 클래스 18개, 라벨 순서 `sorted()` |
| 프롬프트 그룹 | `group_ids(..., "appearance")` + `make_folds(seed=0)` | DeBERTa v7~v12 폴드와 **완전 일치**(폴드별 검증 539/540행, 프롬프트 30개) |
| 토큰 길이 | Qwen2Tokenizer, `max_len=512` | 44~381토큰, 잘림 0건 |
| 모델 배선 | `AdamW`+LoRA, `modules_to_save=['score']` | 어댑터에 `base_model.model.score.weight` 포함 저장·재로딩 확인 |
| 실제 경로 로딩 | 원인 언어 모델(lm_head만 있는 체크포인트) → `Qwen2ForSequenceClassification` | `score.weight` MISSING / `lm_head.weight` UNEXPECTED 처리 후 정상 학습 |
| 학습 루프 | `--dry_run`(랜덤 2층 Qwen2, 2폴드×1에폭, 180행) | loss 감소, 폴드별 Balanced Accuracy 기록, 어댑터·`cv_probs_lora.npy`·`cv_score.json` 생성 |
| 클래스 가중 | `--class_weight sqrt` | 가중 텐서 계산·적용 정상 |
| 클래스 오프셋 | `--tune_class_bias` (겹 2개) | nested 검증 후 과적합이면 자동 기각(2/2 겹 개선이어도 3겹 기준 미달 → 기각) |
| 이어하기 | `--resume` | 저장된 폴드 재사용, 점수 재계산 |
| 추론 | `infer_kaggle.py`(더미 3행) | 5/2개 어댑터 순차 적용, `submission.parquet` + `lora_test_probs.npy`, id 순서 일치 확인 |
| 경로 자동 탐색 | `--input_root`에 체크포인트·번들 배치 | `base_model_dir`/`bundle_dir` 자동 인식 |
| 혼합 가중치 | `blend_probe.py` | 가중치 스윕·최적값·`blend_recommendation.json` 생성. 기존 앙상블 재구성이 0.5964로 원본과 일치 |
| 기존 앙상블 재구성 | `existing/deberta_v12_cv_probs.npy` | 12개 멤버 로그 혼합, 교차검증 점수 0.5964(원본 `summary_v8.json`과 동일) |

## 사용한 라이브러리 버전

- Python 3.12.16, torch 2.15.0+cpu, transformers 5.24.1, peft 0.22.0, accelerate 1.16.0, scikit-learn 1.9.1
- transformers 4.x에서는 `torch_dtype=`, 5.x에서는 `dtype=` 를 쓰므로 두 인자를 모두 시도하도록 작성했습니다.

## 이 환경에서 확인할 수 없었던 것

- **실제 Qwen2.5-3B/7B 학습**: 3B 체크포인트가 없고 GPU도 없어서, 같은 코드 경로를 랜덤 2층 모델로만 검증했습니다.
  DGX에서 `./run_dgx.sh` 첫 실행 시 폴드 0 로그(모델 파라미터 수, 폴드당 소요)를 먼저 확인하세요.
- **Kaggle T4 실제 추론 시간/OOM**: 4,000행 기준 추정치만 제시했습니다. OOM이면 `--batch_size 4`.
- **리더보드 점수**: 학습 후 교차검증 점수로 판단하고, 기존 앙상블과 섞어 제출하세요.

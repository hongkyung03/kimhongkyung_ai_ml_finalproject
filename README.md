# 야구 동작 분류 (투구 / 타격 / 포구)

MediaPipe BlazePose 3D 키포인트로 야구 동작 3가지를 분류합니다.

| 클래스 | 폴더 이름 | 정답 기준 |
|---|---|---|
| 투구 | `pitch` | 앞다리를 들고 내딛으며 팔을 위→아래로 휘둘러 던지는 동작 |
| 타격 | `bat` | 타격 자세에서 몸통을 돌리며 두 팔을 수평으로 휘두르는 동작 |
| 포구 | `catch` | 포수 자세로 쪼그려 앉아 미트로 공을 받는 동작 (한 영상에서 여러 번 반복 가능) |

- 영상 1개 = 동작 1종류 (3~9초, 중앙값 5.5초), 학습은 오른손 동작만
- 소품: 타격은 배트, 포구는 포수 미트 사용
- 영상 앞뒤의 가만히 서 있는 구간도 영상 라벨을 그대로 받음 (학습 때만 `--trim`으로 제거)
- 직접 촬영한 영상 30개: 학습·검증 18개 (낮·밤 2세션 × 정면·좌·우 × 3클래스) + 테스트 12개
- 테스트 영상은 학습·검증과 따로 촬영: 다른 장소 6개 + 왼손 동작 6개 (학습·모델 선택에 사용하지 않음)
- 모든 영상의 동작자는 1명 → 다른 사람에 대한 일반화는 측정하지 못함

## 1. 설치

- Python **3.10**

```bash
conda create -n ai_ml_final python=3.10 -y
conda activate ai_ml_final
pip install -r requirements.txt
```

## 2. 데이터

영상은 저장소에 없습니다. 추출된 키포인트(`.npz`)와 최종 모델 가중치만 포함되어 있으므로 **p2부터 재현하거나, 바로 테스트(p4)를 실행할 수 있습니다.**

```
data/
  raw_videos/<class>/*.MOV      (미포함) 학습·검증 원본 영상
  test_videos/<class>/*.mov     (미포함) 테스트 원본 영상
  raw_keypoints/<class>/*.npz   학습·검증 키포인트 (18개)
  test_keypoints/<class>/*.npz  테스트 키포인트 (12개)
  dataset*/                     (미포함) p2 출력 — p2를 실행하면 생성
checkpoints/
  final_e2b.pth                 최종 모델 (나머지 체크포인트는 run_experiments.sh로 재생성)
results/                        보고서·README에 쓰인 요약 결과만 포함
```

## 3. 재실행 순서 (모든 명령은 이 README가 있는 폴더에서 실행)

```bash
# p1   영상 → 3D 키포인트 (원본 영상이 있을 때만)
python scripts/p1_create_raw_keypoints.py

# p1_2 (사용하지 않음) 수업 템플릿의 바닥 높이 보정·Unity CSV 단계.
#      이 프로젝트의 특징은 모두 골반 중심 기준이라 바닥 높이가 필요 없고,
#      p2는 data/raw_keypoints/를 바로 읽음. Unity CSV는 p4 --unity 로 대체.

# p2   30프레임 창(stride 15)으로 자르고 영상 단위로 train/val 분할
python scripts/p2_create_dataset.py

# p3   학습 (실험 표의 각 실험)
python scripts/p3_train_mlp.py --exp exp0_baseline_mlp                 # 베이스라인 MLP
python scripts/p3_train_mlp.py --exp exp1_vel --feature vel            # 예시
python scripts/p3_train_mlp.py --exp exp2_gru --feature vel --model gru # 예시

# ---- 아래 실험 전체(데이터셋 생성·학습 시드 6개·요약)를 한 번에 (CPU 약 10~15분)
bash scripts/run_experiments.sh          # 다른 파이썬: PY=/path/python bash scripts/run_experiments.sh

# ---- 세션 분할: 한 촬영 세션(1=낮, 2=밤 = 파일명 front2 등) 영상 전부를 val (각도는 학습에서 모두 봄)
python scripts/p2_create_dataset.py --val_session 2 --trim         # → data/dataset_session2_trim/

# ---- 각도 분할 (leave-one-view-out): 한 각도의 영상 전부를 val로 빼고 3번 학습
# 파일명 끝의 _front / _left / _right 로 각도를 구분
for v in front left right; do
  python scripts/p2_create_dataset.py --val_view $v                 # → data/dataset_view_$v/
  python scripts/p3_train_mlp.py --exp exp0v_baseline_$v --dataset dataset_view_$v
  python scripts/p2_create_dataset.py --val_view $v --trim          # 학습 영상 앞뒤 정지 구간 제거
  python scripts/p3_train_mlp.py --exp exp1v_trim_$v --dataset dataset_view_${v}_trim
done
# E2a/E2b/E3: 각도 문제 대응 (모두 E1의 --trim 위에서 한 가지씩만 바꿈)
for v in front left right; do
  python scripts/p2_create_dataset.py --val_view $v --trim --yaw    # 영상별 몸 방향 정렬 → *_trim_yaw/
  python scripts/p3_train_mlp.py --exp exp2a_yaw_$v   --dataset dataset_view_${v}_trim_yaw
  python scripts/p3_train_mlp.py --exp exp2b_inv_$v   --dataset dataset_view_${v}_trim --feature inv
  python scripts/p3_train_mlp.py --exp exp3_augyaw_$v --dataset dataset_view_${v}_trim --aug_yaw
done
python scripts/p3b_view_split_summary.py --prefix exp0v_baseline     # 3 fold 합친 혼동 행렬·각도별 표
python scripts/p3b_view_split_summary.py --prefix exp1v_trim         # (exp2a_yaw, exp2b_inv, exp3_augyaw 도 동일)
python scripts/p3d_window_timeline.py --prefix exp0v_baseline exp1v_trim   # 창별 예측 타임라인

# ---- 시드 안정성: 위 학습을 --seed 0~4 로 반복 (exp 이름 <prefix>_s<k>_<view>)
for s in 0 1 2 3 4; do for v in front left right; do
  python scripts/p3_train_mlp.py --exp exp0v_baseline_s${s}_$v --dataset dataset_view_$v --seed $s
  python scripts/p3_train_mlp.py --exp exp1v_trim_s${s}_$v --dataset dataset_view_${v}_trim --seed $s
  python scripts/p3_train_mlp.py --exp exp2a_yaw_s${s}_$v --dataset dataset_view_${v}_trim_yaw --seed $s
  python scripts/p3_train_mlp.py --exp exp2b_inv_s${s}_$v --dataset dataset_view_${v}_trim --feature inv --seed $s
  python scripts/p3_train_mlp.py --exp exp3_augyaw_s${s}_$v --dataset dataset_view_${v}_trim --aug_yaw --seed $s
done
  python scripts/p3b_view_split_summary.py --prefix exp0v_baseline_s$s
  python scripts/p3b_view_split_summary.py --prefix exp1v_trim_s$s
  python scripts/p3b_view_split_summary.py --prefix exp2a_yaw_s$s
  python scripts/p3b_view_split_summary.py --prefix exp2b_inv_s$s
  python scripts/p3b_view_split_summary.py --prefix exp3_augyaw_s$s
done
python scripts/p3c_seed_summary.py --prefixes exp0v_baseline exp1v_trim exp2a_yaw exp2b_inv exp3_augyaw --seeds 0 1 2 3 4

# p5   데이터셋 분석 그림 (모델 불필요) → results/data_viz/
python scripts/p5_data_viz.py            # 원본 영상이 없으면 --no-video (영상 썸네일 그림 제외)
                                         # V1 썸네일 그림은 얼굴이 보여 레포에 포함하지 않음 (로컬 생성)

# p4   테스트셋 평가
python scripts/p4_predict.py --exp final_e2b
```

- p3 결과: `checkpoints/<exp>.pth`, `results/<exp>/` (학습 곡선, 검증 혼동 행렬), `results/experiments.csv` (실험 요약)
- p4 결과: `results/test_<exp>/` (테스트 혼동 행렬, 영상별 예측 `predictions.csv`, 시간별 확률 그래프)

## 4. 데모 실행

`data/test_videos/<class>/`에 테스트 원본 영상이 있어야 합니다.

```bash
python scripts/p4_predict.py --exp final_e2b --demo --speed 0.5 --hold 2
```

→ `data/output/demo_final_e2b.mp4`: 원본 영상 위 스켈레톤, 정답(TRUE), 예측(PRED), 클래스별 확신도 막대, 클립 최종 결과. 틀리면 빨간색으로 표시됩니다.

파일 하나만 예측하고 Unity용 CSV를 만들려면:

```bash
python scripts/p4_predict.py --exp final_e2b --input data/test_keypoints/pitch/<name>.npz --unity
```

## 5. 결과 요약

모든 숫자는 시드 6개 평균 ± 표준편차, 마지막 epoch 가중치. `bash scripts/run_experiments.sh`로 재현.

**검증 (각도 분할: 한 각도 영상 전부를 val, 3 fold 합산)** — 최종 모델 선택 기준

| 실험 | 바꾼 것 | 창 정확도 | 영상 정확도 |
|---|---|---|---|
| E0 | 베이스라인 MLP (B, 30, 99) | 0.53 ± 0.03 | 0.61 |
| E1 | + 학습 영상 앞뒤 정지 구간 제거 | 0.66 ± 0.01 | 0.82 |
| E2a | E1 + 영상별 몸 방향 정렬 | 0.82 ± 0.00 | 0.84 |
| **E2b (최종)** | E1 + 수직축 회전 불변 특징 (B, 30, 66) | **0.87 ± 0.01** | **0.98** |
| E3 | E1 + 무작위 회전 증강 | 0.85 ± 0.01 | 0.94 |

**테스트 (학습·모델 선택에 쓰지 않음)** — `results/test_summary/`

| 모델 | 다른 장소: 영상 / 창 | 왼손: 영상 / 창 |
|---|---|---|
| E0 베이스라인 | 1.00 / 0.98 | 0.75 / 0.62 |
| **E2b 최종** | **1.00 / 0.96** | **0.89 / 0.81** |

- 다른 장소 테스트의 각도(정면·우측)는 학습에도 있음 → 각도 일반화가 아니라 장소·조명 일반화 확인
- 왼손 테스트 창 재현율: 타격 0.39 → 0.86으로 크게 올랐지만 투구는 0.59 → 0.51로 오히려 낮아짐
- 남은 실패: 왼손 투구의 앞부분(와인드업)이 타격으로 분류됨. `pitcher_right_lefthand`는 타격 0.51 / 투구 0.49로 영상 판정이 뒤집힘 (`results/test_summary/timeline_final_e2b.png`)
- 각도 분할 검증에서도 '투구 → 타격' 창은 22(E0) → 15(E1) → 21(E2b)개로 결국 줄지 않음

## 6. 어려웠던 점과 한계

| 항목 | 내용 | 대응 |
|---|---|---|
| 회전 메타데이터 | iPhone 세로 영상의 회전 정보를 OpenCV 4.11이 자동 적용하지 않아 키포인트가 옆으로 누운 채 추출됨 | `CAP_PROP_ORIENTATION_AUTO=1` 추가 후 30개 전부 재추출·실험 재실행. 추출 직후 \|dy\| > \|dx\|, 엉덩이 폭(12–25 cm) 확인 |
| 방향 정렬(E2a) | 배트를 쥔 자세에서 엉덩이 선 방향 추정이 틀려 우측 fold 타격 재현율 0.40 | 방향을 추정하지 않는 회전 불변 특징(E2b)으로 전환 |
| 왼손 투구 (미해결) | 회전 불변 특징이 팔을 뻗는 방향 정보를 버려 왼손 투구 창 재현율이 E0보다 낮음 | 아래 개선 방안 1 |
| 시간 모델 (미실행) | GRU · 1D-CNN 은 `p3 --model gru / cnn` 코드만 있고 같은 프로토콜로 비교하지 못함 | 아래 개선 방안 3 |
| 정지 구간 임계값 | 0.25는 에너지 곡선을 눈으로 보고 정함 (검증 점수로 고르지 않음) | 다른 사람 데이터가 생기면 그 검증 데이터로 다시 정함 |
| 데이터 규모 | 동작자 1명, 클래스당 학습 영상 6개 → 한 번 결과가 흔들려 시드 6개 평균으로 보고 | 아래 개선 방안 4 |

## 7. 개선 방안 (시간이 더 있다면)

| 순서 | 실험 | 원인 | 성공 판단 기준 |
|---|---|---|---|
| 1 | 좌우 반전 증강 (학습 창 x축 반전) | 왼손 투구 실패. V4에서 반전만으로 5-NN 일치율 77% → 84% | 왼손 투구 창 재현율 0.51이 오르는가 |
| 2 | '대기' 클래스 또는 낮은 확신도 창을 영상 판정 투표에서 제외 | 동작 전 준비·정지 창 오류 | '투구 → 타격' 21개 창이 줄어드는가 |
| 3 | 시간 모델 GRU / 1D-CNN | Flatten MLP의 순서 정보 부족 | E2b와 같은 각도 분할 · 시드 6개에서 준비 자세와 팔 스윙을 구분하는가 |
| 4 | 다른 사람 2–3명 추가 촬영, 사람 단위로 빼는 분할 | 동작자 1명 한계 | 처음 보는 사람에 대한 영상 정확도

#!/usr/bin/env bash
# 모든 실험 재실행 (p2 데이터셋 → p3 학습 × 시드 6개 → p3b fold 합산 → p3c 시드 비교)
#   bash scripts/run_experiments.sh                 # README 폴더에서 실행
#   PY=/path/to/python bash scripts/run_experiments.sh
#
# 평가 방식 2가지
#   view    : 한 각도의 영상 전부를 val (처음 보는 각도)       fold = front left right
#   session : 한 촬영 세션 영상 전부를 val (각도는 학습에서 봄)  fold = session1 session2
# 실험 (E1부터는 한 가지씩만 추가)
#   exp0 baseline : 수업 제공 MLP, 좌표 그대로
#   exp1 trim     : + 학습 영상 앞뒤 정지 구간 제거
#   exp2a yaw     : E1 + 영상별 몸 방향 정렬
#   exp2b inv     : E1 + 수직축 회전 불변 특징
#   exp3 augyaw   : E1 + 무작위 수직축 회전 증강
set -e
PY=${PY:-python}
SEEDS="42 0 1 2 3 4"

sfx() { [ "$1" = 42 ] && echo "" || echo "_s$1"; }

echo "== p2 datasets"
for v in front left right; do
  $PY scripts/p2_create_dataset.py --val_view $v            > /dev/null
  $PY scripts/p2_create_dataset.py --val_view $v --trim     > /dev/null
  $PY scripts/p2_create_dataset.py --val_view $v --trim --yaw > /dev/null
done
for s in 1 2; do
  $PY scripts/p2_create_dataset.py --val_session $s         > /dev/null
  $PY scripts/p2_create_dataset.py --val_session $s --trim  > /dev/null
done

train() {  # train <exp> <dataset> <seed> [extra p3 args...]
  local exp=$1 ds=$2 seed=$3; shift 3
  $PY scripts/p3_train_mlp.py --exp "$exp" --dataset "$ds" --seed "$seed" "$@" > /dev/null 2>&1 \
    || { echo "FAILED: $exp"; exit 1; }
}

for seed in $SEEDS; do
  x=$(sfx $seed)
  echo "== seed $seed"
  for v in front left right; do
    train exp0v_baseline${x}_$v dataset_view_$v           $seed --note "E0 baseline, val=$v"
    train exp1v_trim${x}_$v     dataset_view_${v}_trim     $seed --note "E1 trim, val=$v"
    train exp2a_yaw${x}_$v      dataset_view_${v}_trim_yaw $seed --note "E2a trim+yaw align, val=$v"
    train exp2b_inv${x}_$v      dataset_view_${v}_trim     $seed --feature inv --note "E2b trim+inv feature, val=$v"
    train exp3_augyaw${x}_$v    dataset_view_${v}_trim     $seed --aug_yaw --note "E3 trim+yaw aug, val=$v"
  done
  for s in 1 2; do
    train exp0s_baseline${x}_session$s dataset_session$s      $seed --note "E0 baseline, val=session$s"
    train exp1s_trim${x}_session$s     dataset_session${s}_trim $seed --note "E1 trim, val=session$s"
  done
  for p in exp0v_baseline exp1v_trim exp2a_yaw exp2b_inv exp3_augyaw; do
    $PY scripts/p3b_view_split_summary.py --prefix $p$x > /dev/null
  done
  for p in exp0s_baseline exp1s_trim; do
    $PY scripts/p3b_view_split_summary.py --prefix $p$x --folds session1 session2 > /dev/null
  done
done

echo "== seed summaries"
$PY scripts/p3c_seed_summary.py --prefixes exp0v_baseline exp1v_trim exp2a_yaw exp2b_inv exp3_augyaw --seeds 0 1 2 3 4
$PY scripts/p3c_seed_summary.py --prefixes exp0s_baseline exp1s_trim --seeds 0 1 2 3 4

# ---- 최종 모델: 기본 분할(클래스마다 영상 1개 val) + 마지막 epoch 가중치 → 테스트셋 평가
echo "== final models + test"
$PY scripts/p2_create_dataset.py        > /dev/null
$PY scripts/p2_create_dataset.py --trim > /dev/null
for seed in $SEEDS; do
  x=$(sfx $seed)
  train final_e0$x  dataset      $seed --ckpt last --note "FINAL E0 baseline"
  train final_e1$x  dataset_trim $seed --ckpt last --note "FINAL E1 trim"
  train final_e2b$x dataset_trim $seed --ckpt last --feature inv --note "FINAL E2b trim+inv"
  train final_e3$x  dataset_trim $seed --ckpt last --aug_yaw --note "FINAL E3 trim+aug yaw"
done
$PY scripts/p4b_test_summary.py --exps final_e0 final_e1 final_e2b final_e3 --main final_e2b

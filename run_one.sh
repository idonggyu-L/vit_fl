#!/usr/bin/env bash
# 런 하나 실행.  사용: ./run_one.sh GPU DEF SEED [ATK=adaptive]
#   DEF = mkrum | flame | fltrust | flare | mm | protow(FedPD) | ours(FedCRUM)
#   ATK = adaptive(LPA-AC) | LPA | LGA | badnet
# 환경변수: PYTHON(기본 python), EPOCHS(300), LOGDIR(logs), DONEDIR(done), WANDB_MODE(disabled)
set -u
GPU=$1; def=$2; seed=$3; atk=${4:-adaptive}
PY=${PYTHON:-python}; EPOCHS=${EPOCHS:-300}; LOGDIR=${LOGDIR:-logs}; DONEDIR=${DONEDIR:-done}
cd "$(dirname "$0")"; mkdir -p "$LOGDIR" "$DONEDIR" .locks save
name="vit_${def}_${atk}_m0.1_s${seed}"; LOG="$LOGDIR/$name.log"

# 같은 런이 이미 돌고 있으면 건너뜀 (프로세스가 죽으면 잠금도 자동으로 풀림)
exec 9> ".locks/${LOGDIR//\//_}_$name"; flock -n 9 || { echo "running, skip: $name"; exit 0; }
[ -e "$DONEDIR/$name" ] && { echo "done, skip: $name"; exit 0; }
[ -e "$LOG" ] && { mkdir -p "$LOGDIR/_incomplete"; mv "$LOG" "$LOGDIR/_incomplete/$name.$(date +%m%d_%H%M%S).log"; }

ATK_ARGS=(--attack "$atk"); [ "$atk" = adaptive ] && ATK_ARGS+=(--ada_mode 1 --ada_assume flame)
case "$def" in
  ours) DEF_ARGS=(--defence protobandit --pb_rule 1 --pb_rule_dets maha --pb_aug_abs 0 --pb_perturb_peer 1 --pb_no_anchor 1
                  --pb_probe_n 10 --pb_rule_drop 0.0 --pb_rule_keep 0.7 --noise 0.0) ;;
  mkrum) DEF_ARGS=(--defence mkrum --k 2) ;;
  flame|fltrust|flare|mm|protow) DEF_ARGS=(--defence "$def") ;;
  *) echo "unknown DEF: $def"; exit 2 ;;
esac

echo "$(date '+%F %T') start $name (GPU $GPU)"
CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2} WANDB_MODE=${WANDB_MODE:-disabled} \
"$PY" -u main_fed.py --dataset cifar --model vit --lr 0.03 "${ATK_ARGS[@]}" "${DEF_ARGS[@]}" \
  --epochs "$EPOCHS" --local_ep 2 --p 0.5 --malicious 0.1 --mal_pool spread \
  --seed "$seed" --gpu 0 --triggerX 27 --triggerY 27 > "$LOG" 2>&1
rc=$?; rounds=$(grep -c '^Round ' "$LOG")
[ "$rc" -eq 0 ] && [ "$rounds" -eq "$EPOCHS" ] && touch "$DONEDIR/$name"
echo "$(date '+%F %T') end   $name rc=$rc rounds=$rounds/$EPOCHS"
[ "$rc" -eq 0 ]

#!/usr/bin/env bash
# 전체 비교 실행.  사용: GPUS="0" PER_GPU=1 ./run_all.sh
# 기본 15런 = 베이스라인 5종 × LPA-AC × seed 1–3. 끝난 런은 건너뛰므로 중단 후 그대로 다시 실행하면 된다.
# 환경변수: GPUS("0 1"), PER_GPU(GPU당 동시 런 수), DEFS, SEEDS, ATKS, PYTHON
set -u
cd "$(dirname "$0")"
GPUS=${GPUS:-0}; PER_GPU=${PER_GPU:-1}; SEEDS=${SEEDS:-1 2 3}; ATKS=${ATKS:-adaptive}
DEFS=${DEFS:-mkrum flame fltrust flare mm}
# 데이터셋은 먼저 한 번만 받는다 (여러 런이 동시에 받으면 파일이 깨짐)
"${PYTHON:-python}" -c "from torchvision.datasets import CIFAR10; CIFAR10('./data/cifar', train=True, download=True)" || exit 1
worker() { for seed in $SEEDS; do for atk in $ATKS; do for def in $DEFS; do ./run_one.sh "$1" "$def" "$seed" "$atk"; done; done; done; }
for slot in $(seq "$PER_GPU"); do for g in $GPUS; do worker "$g" & sleep 3; done; done
wait
"${PYTHON:-python}" summarize.py

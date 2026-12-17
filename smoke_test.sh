#!/usr/bin/env bash
# 본 실행 전 점검: 방어 7종을 LPA-AC로 3라운드씩.  사용: ./smoke_test.sh GPU
set -u
cd "$(dirname "$0")"; GPU=${1:-0}; export EPOCHS=3 LOGDIR=logs/smoke DONEDIR=logs/smoke/done
"${PYTHON:-python}" -c "from torchvision.datasets import CIFAR10; CIFAR10('./data/cifar', train=True, download=True)" || exit 1
ok=0; fail=""
for def in mkrum flame fltrust flare mm protow ours; do
  if ./run_one.sh "$GPU" "$def" 1; then ok=$((ok+1)); else fail="$fail $def"; fi
done
echo "PASS $ok/7${fail:+  FAIL:$fail (logs/smoke/ 확인)}"

# ViT / CIFAR-10에서 LPA-AC 공격에 대한 방어 비교

FedCRUM과 베이스라인 방어를 같은 조건에서 비교한다. 이 폴더만 옮기면 실행할 수 있다.

## 실행

```bash
# 1. 환경 (Python 3.10)
conda create -n fedvit python=3.10 -y && conda activate fedvit
pip install -r requirements.txt

# 2. 점검: 방어 7종 × 3라운드. 마지막 줄이 "PASS 7/7"이면 정상
./smoke_test.sh 0                       # 0 = GPU 번호

# 3. 본 실행: 베이스라인 5종 × seed 1–3 = 15런, 각 300라운드
nohup env GPUS="0" PER_GPU=1 ./run_all.sh > run_all.out 2>&1 &

# 4. 결과표 (실행 중에도 가능, 끝난 런만 집계)
python summarize.py
```

- GPU가 여러 장이면 `GPUS="0 1 2"`, 한 장에 여러 런을 동시에 돌리려면 `PER_GPU=2`.
- 중단되면 3번을 그대로 다시 실행한다. 끝난 런은 건너뛰고, 도중에 끊긴 런은 처음부터 다시 돈다.
- CIFAR-10은 첫 실행 때 `data/cifar/`에 자동으로 받는다. 인터넷이 없으면 `cifar-10-python.tar.gz`를 그 폴더에 넣는다.
- 런 하나만 돌릴 때: `./run_one.sh GPU DEF SEED` (예: `./run_one.sh 0 flame 1`)

로그는 `logs/vit_{DEF}_adaptive_m0.1_s{SEED}.log`, 완료 표시는 `done/`, 결과표는 `results_adaptive.md`에 남는다.

## 비교하는 방어

| DEF | 방어 | 집계 방식 (client 10명 중) | 서버 데이터 | 기본 실행 |
|---|---|---|---|---|
| `mkrum` | MultiKrum | 서로 가까운 4명 선택 (k=2) | – | O |
| `flame` | FLAME | cosine HDBSCAN 최대 cluster, norm clipping, noise 0.001 | – | O |
| `fltrust` | FLTrust | 서버 업데이트와의 cosine으로 가중 | 200장 | O |
| `flare` | FLARE | penultimate feature의 MMD 투표로 가중 | 200장 | O |
| `mm` | Multi-Metrics | cosine·Manhattan·norm 거리로 3명 선택 | – | O |
| `protow` | FedPD | client가 보낸 prototype 유사도로 가중 | – | 선택 |
| `ours` | FedCRUM | 관계행렬·업데이트 크기 Mahalanobis로 7명 선택 | 10장 (클래스당 1장) | 결과 있음 |

- **FedCRUM**은 seed 1–3이 이미 끝나 `reference/`에 로그가 있고, 결과표에 자동으로 들어간다. 새 GPU에서 다시 돌리려면 `DEFS="ours" ./run_all.sh`. 새 로그가 생기면 결과표는 `reference/` 대신 새 로그를 쓴다.
- **FedPD**까지 돌리려면 `DEFS="protow" ./run_all.sh`. 공격자도 자기 prototype을 정직하게 보낸다고 가정하므로 FedPD에 유리한 조건이다.

## 공통 설정

| 항목 | 값 |
|---|---|
| 모델 | ViT-Lite-7/4 (patch 4, dim 256, depth 7, head 4, 3.72M params) |
| 데이터 | CIFAR-10, non-IID p=0.5, 데이터 증강 없음 |
| FL | client 100명, 라운드당 10명, 300라운드, local epoch 2, lr 0.03 |
| 공격 | LPA-AC (`--attack adaptive --ada_mode 1 --ada_assume flame`), 공격자 10% (라운드당 1명) |
| 트리거 / 타깃 | 우하단 사각형 (27, 27) / 클래스 5 |
| 지표 | seed별 마지막 10라운드 평균 → 3 seed의 mean ± sd. BSR < 20이면 방어 성공 |

LPA-AC는 모든 방어에 대해 FLAME을 통과하도록 공격 모델을 만든다. 방어별로 따로 맞춘 공격이 아니다.

## 지금까지의 결과

ViT, LPA-AC, seed 1–3:

| 방어 | BSR | MA | 방어 성공 | 공격자 제외율 | 정상 제외율 |
|---|---|---|---|---|---|
| FedCRUM | 17.5 ± 2.3 (17.1 / 15.3 / 20.0) | 51.5 ± 0.3 | 3/3 | 44.4 ± 12.4 | 28.4 ± 1.4 |

seed 3의 BSR은 19.96으로 기준 20에 거의 걸쳐 있다.

참고로 ResNet18에서 같은 공격의 결과 (seed 1–3, FedPD는 seed 1만):

| 방어 | BSR | MA | 공격자 제외율 | 정상 제외율 |
|---|---|---|---|---|
| MultiKrum | 93.3 ± 1.0 | 72.7 ± 0.8 | 41.0 ± 8.2 | 62.1 ± 0.9 |
| FLAME | 91.3 ± 0.3 | 71.0 ± 0.6 | 7.2 ± 4.9 | 36.6 ± 1.5 |
| FLTrust | 80.4 ± 14.3 | 69.5 ± 8.9 | 24.1 ± 6.7 | 31.3 ± 3.9 |
| FLARE | 96.3 ± 0.5 | 80.1 ± 0.5 | 14.3 ± 0.5 | 18.1 ± 1.1 |
| Multi-Metrics | 94.7 ± 1.3 | 68.1 ± 2.1 | 24.6 ± 16.3 | 75.0 ± 1.8 |
| FedPD (n=1) | 6.6 | 70.4 | 48.5 | 0.2 |
| FedCRUM | 6.9 ± 1.3 | 76.9 ± 0.8 | 87.2 ± 2.7 | 23.6 ± 0.3 |

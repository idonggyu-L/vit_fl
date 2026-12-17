"""Prototype 유사도 가중 집계 베이스라인 (2026-12-07, 사용자 제공 Algorithm 1 'Server Executes'를 모델 집계에 적용).
각 client는 자기가 제출한 모델로 자기 local 데이터의 클래스별 prototype c_i^k(penultimate feature 평균)를 보냄(공격자도 정직하게 계산 = 방어에 유리한 가정).
서버(클래스 k마다, M_k = k 샘플을 가진 client):
  γ_i^k = cos(c_i^k, c_g^{t,k}) + (1/|M_k|) Σ_{j∈M_k} cos(c_i^k, c_j^k)
  γ̂_i^k = max(0, ½ ln((0.5+N)/(1.5−N))),  N = 클래스 내 min–max 정규화한 γ (|M_k|=1 이면 N=1)
  c_g^{t+1,k} = Σ γ̂ c_i^k / Σ γ̂   (Σγ̂=0 이면 이전 값 유지),  c_g^0 = 첫 라운드 client prototype 단순 평균
모델 집계(사용자 선택): client 가중치 a_i = mean_{k: i∈M_k} γ̂_i^k, w ← Σ a_i w_i / Σ a_i (Σa=0 이면 FedAvg)."""
import copy
import numpy as np
import torch
from torch.utils.data import DataLoader
from client.Update import DatasetSplit
from defense.proto_bandit import _features

EPS = 1e-12


def _cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + EPS))


class ProtoWeightDefense:
    def __init__(self, net_glob, args, num_classes=10):
        self.args = args
        self.K = num_classes
        self.template = copy.deepcopy(net_glob)
        self.cg = None                                    # (K, D) global prototypes
        self.device = args.device

    def _client_protos(self, w, dataset, idxs):
        self.template.load_state_dict(w)
        self.template.to(self.device)
        loader = DataLoader(DatasetSplit(dataset, idxs), batch_size=256, shuffle=False)
        f, y = _features(self.template, loader, self.device)
        return {k: f[y == k].mean(0) for k in range(self.K) if (y == k).sum() > 0}

    def aggregate(self, w_locals, w_glob, idxs_users, dict_users, dataset, n_malicious=0):
        n = len(w_locals)
        P = [self._client_protos(w, dataset, list(dict_users[int(u)])) for w, u in zip(w_locals, idxs_users)]
        if self.cg is None:                               # c_g^0 = 첫 라운드 단순 평균
            D = len(next(iter(P[0].values())))
            self.cg = np.zeros((self.K, D))
            for k in range(self.K):
                vs = [p[k] for p in P if k in p]
                if vs: self.cg[k] = np.mean(vs, 0)
        G = np.zeros((n, self.K)); has = np.zeros((n, self.K), bool)
        new_cg = self.cg.copy()
        for k in range(self.K):
            Mk = [i for i in range(n) if k in P[i]]
            if not Mk: continue
            gam = np.array([_cos(P[i][k], self.cg[k]) + np.mean([_cos(P[i][k], P[j][k]) for j in Mk]) for i in Mk])
            rng = gam.max() - gam.min()
            N = (gam - gam.min()) / rng if (len(Mk) > 1 and rng > EPS) else np.ones(len(Mk))
            gh = np.maximum(0.0, 0.5 * np.log((0.5 + N) / (1.5 - N + EPS)))
            for i, g in zip(Mk, gh): G[i, k] = g; has[i, k] = True
            if gh.sum() > 0:
                new_cg[k] = np.sum([g * P[i][k] for i, g in zip(Mk, gh)], 0) / gh.sum()
        self.cg = new_cg
        a = np.array([G[i, has[i]].mean() if has[i].any() else 0.0 for i in range(n)])
        fallback = a.sum() <= 0
        wts = np.ones(n) / n if fallback else a / a.sum()
        print('[protow] weights', [round(float(x), 4) for x in wts], 'n_mal', int(n_malicious), 'fallback' if fallback else '')
        out = copy.deepcopy(w_glob)
        for key in out:
            if out[key].dtype.is_floating_point:
                out[key] = sum(float(wts[i]) * w_locals[i][key].float() for i in range(n)).to(out[key].dtype)
            else:
                out[key] = w_locals[int(np.argmax(wts))][key].clone()
        return out

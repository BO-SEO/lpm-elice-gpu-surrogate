"""GPU(PyTorch CUDA) 가우스 과정 회귀 — sklearn 추정기 모양 (fit/predict). v2: 가명화·정규화된 입력을 그대로 받는다.

v1(elice_gpu_run/gp_torch.py)과 같은 식: 입력 표준화, 출력 표준화, ARD Matern 5/2 + 잡음, 로그 주변 우도를 Adam 으로 최대화(시작점 3개 중 최선).
v1 이 안에서 하던 log t · log y 변환은 반출 전에 내부에서 해 두었다(입력 x1 = 정규화된 log t, 출력 = 정규화된 log y).
그래서 여기서는 log·exp 를 하지 않고, 예측도 정규화 공간 값으로 돌려준다(원래 단위 복원은 내부 restore_score.py).
v2 추가: predict(X, return_std=True) — 예측 표준편차(잡음 포함, 정규화 공간). [6] 불확실성 보정에 쓴다.
장치: 환경변수 LPM_DEVICE(cpu/cuda)가 있으면 그것, 없으면 CUDA 가 있으면 cuda.
"""
import os

import numpy as np
import torch
from sklearn.base import BaseEstimator, RegressorMixin


def pick_device():
    want = os.environ.get("LPM_DEVICE", "").strip().lower()
    if want == "cpu":
        return torch.device("cpu")
    if want == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("LPM_DEVICE=cuda 인데 CUDA 를 쓸 수 없다")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


DEV = pick_device()


def _k(A, B, ls, sf):
    d = torch.cdist(A / ls, B / ls)
    s5 = 5 ** 0.5 * d
    return sf * (1 + s5 + 5.0 / 3.0 * d ** 2) * torch.exp(-s5)


class TorchGP(BaseEstimator, RegressorMixin):
    def __init__(self, iters=300, lr=0.05, starts=3, seed=0):
        self.iters, self.lr, self.starts, self.seed = iters, lr, starts, seed

    def _x(self, X):
        X = np.array(X, float)
        return torch.tensor((X - self.xm_) / self.xs_, dtype=torch.float64, device=DEV)

    def fit(self, X, y):
        X = np.array(X, float)
        self.xm_, self.xs_ = X.mean(0), X.std(0) + 1e-12
        X = (X - self.xm_) / self.xs_
        ly = np.asarray(y, float); self.ym_, self.ys_ = ly.mean(), ly.std() + 1e-12
        Xt = torch.tensor(X, dtype=torch.float64, device=DEV)
        yt = torch.tensor((ly - self.ym_) / self.ys_, dtype=torch.float64, device=DEV)
        n = len(yt); g = torch.Generator().manual_seed(self.seed); best = None
        for s in range(self.starts):
            p = {"lls": (torch.rand(X.shape[1], generator=g, dtype=torch.float64) * 2 - 0.5).to(DEV).requires_grad_(),
                 "lsf": torch.zeros(1, dtype=torch.float64, device=DEV).requires_grad_(),
                 "lsn": torch.full((1,), -6.0, dtype=torch.float64, device=DEV).requires_grad_()}
            opt = torch.optim.Adam(p.values(), lr=self.lr)
            for _ in range(self.iters):
                opt.zero_grad()
                nll = self._nll(Xt, yt, p, n); nll.backward(); opt.step()
                with torch.no_grad():
                    p["lsn"].clamp_(-18.4, -2.3)
            v = float(self._nll(Xt, yt, p, n))
            if best is None or v < best[0]:
                best = (v, {k: t.detach().clone() for k, t in p.items()})
        self.p_ = best[1]
        K = self._K(Xt, self.p_, n)
        self.L_ = torch.linalg.cholesky(K)
        self.a_ = torch.cholesky_solve(yt[:, None], self.L_)
        self.Xt_ = Xt
        return self

    def _K(self, Xt, p, n):
        return _k(Xt, Xt, torch.exp(p["lls"]), torch.exp(p["lsf"])) + (torch.exp(p["lsn"]) + 1e-10) * torch.eye(n, dtype=torch.float64, device=DEV)

    def _nll(self, Xt, yt, p, n):
        L = torch.linalg.cholesky(self._K(Xt, p, n))
        a = torch.cholesky_solve(yt[:, None], L)
        return 0.5 * (yt[:, None] * a).sum() + torch.log(torch.diagonal(L)).sum()

    def predict(self, X, return_std=False):
        Ks = _k(self._x(X), self.Xt_, torch.exp(self.p_["lls"]), torch.exp(self.p_["lsf"]))
        mu = (Ks @ self.a_).squeeze(1)
        out = mu.cpu().numpy() * self.ys_ + self.ym_
        if not return_std:
            return out
        v = torch.linalg.solve_triangular(self.L_, Ks.T, upper=False)
        var = torch.exp(self.p_["lsf"]) + torch.exp(self.p_["lsn"]) + 1e-10 - (v ** 2).sum(0)
        sd = torch.sqrt(torch.clamp(var, min=1e-18)).cpu().numpy() * self.ys_
        return out, sd

    def params(self):
        """모델 버전 기록용 하이퍼파라미터(정규화 공간)."""
        return {"길이척도": [float(x) for x in torch.exp(self.p_["lls"]).cpu()], "신호분산": float(torch.exp(self.p_["lsf"])),
                "잡음분산": float(torch.exp(self.p_["lsn"])), "x평균": [float(x) for x in self.xm_], "x표준편차": [float(x) for x in self.xs_],
                "y평균": float(self.ym_), "y표준편차": float(self.ys_)}

"""[4] 데이터 양 결정 실험 GPU 대규모판 — v2(가명화·정규화 입력).

v1(elice_gpu_run/precision_gpu.py)과 같은 계산: 학습 수 n = 10..50 (50형상 안에서 무작위), n 마다 REP 회.
  GP  : 배치 GP(ARD Matern 5/2 + 잡음, Adam 300, 시작점 3) — REP × 9 목표 × 3 시작점을 한꺼번에.
  MLP : 배치 MLP(64×3, SiLU, AdamW, 코사인 3000 epoch) — REP × 시드 5 를 한꺼번에.
v1 이 안에서 하던 log t · log y 는 반출 전에 내부에서 해 두었다. 그래서 여기서는 log·exp 를 하지 않고,
예측(정규화 공간)과 부분집합 번호를 precision_preds.npz 로 남긴다. 평균 오차·판정 정답률·위험 오판은 원래 단위가 필요하므로
내부 restore_score.py 가 v1 과 같은 식으로 계산한다(MLP 는 시드별 예측을 복원한 뒤 평균 — v1 과 같은 순서).
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gp_torch import pick_device

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
XC = ["x1", "x2", "x3"]
TG = [f"y{i}" for i in range(1, 10)]
NS = [10, 15, 20, 25, 30, 35, 40, 45, 50]


def _prep_x(X):
    X = X.clone()
    m, s = X.mean(-2, keepdim=True), X.std(-2, keepdim=True, unbiased=False) + 1e-12
    return X, m, s


def gp_batch(Xtr, Ytr, Xte, iters=300, lr=0.05, starts=3, seed=0):
    """Xtr (R, n, 3), Ytr (R, n, T) → 예측 평균 (R, m, T), 정규화 공간."""
    dev, dt = Xtr.device, torch.float64
    R, n, _ = Xtr.shape; T = Ytr.shape[-1]; m = Xte.shape[0]
    Xl, xm, xs = _prep_x(Xtr)
    Xn = (Xl - xm) / xs
    Xen = (Xte.clone()[None] - xm) / xs
    L = Ytr; ym, ys = L.mean(1, keepdim=True), L.std(1, keepdim=True, unbiased=False) + 1e-12
    Yn = (L - ym) / ys
    B = R * T * starts
    XB = Xn[:, None, None].expand(R, T, starts, n, 3).reshape(B, n, 3)
    yB = Yn.permute(0, 2, 1)[:, :, None].expand(R, T, starts, n).reshape(B, n)
    g = torch.Generator().manual_seed(seed)
    lls = (torch.rand(B, 3, generator=g, dtype=dt) * 2 - 0.5).to(dev).requires_grad_()
    lsf = torch.zeros(B, dtype=dt, device=dev).requires_grad_()
    lsn = torch.full((B,), -6.0, dtype=dt, device=dev).requires_grad_()
    eye = torch.eye(n, dtype=dt, device=dev)

    def K(ls, sf, sn):
        d = torch.cdist(XB / ls[:, None], XB / ls[:, None]); s5 = 5 ** 0.5 * d
        return sf[:, None, None] * (1 + s5 + 5 / 3 * d ** 2) * torch.exp(-s5) + (sn[:, None, None] + 1e-10) * eye

    def nll_each():
        Lc = torch.linalg.cholesky(K(torch.exp(lls), torch.exp(lsf), torch.exp(lsn)))
        a = torch.cholesky_solve(yB[..., None], Lc)
        return 0.5 * (yB[..., None] * a).sum((1, 2)) + torch.log(torch.diagonal(Lc, dim1=1, dim2=2)).sum(1)

    opt = torch.optim.Adam([lls, lsf, lsn], lr=lr)
    for _ in range(iters):
        opt.zero_grad(); nll_each().sum().backward(); opt.step()
        with torch.no_grad():
            lsn.clamp_(-18.4, -2.3)
    with torch.no_grad():
        v = nll_each().reshape(R, T, starts)
        best = v.argmin(-1)
        sel = (torch.arange(R * T, device=dev) * starts + best.reshape(-1).to(dev))
        ls, sf, sn = torch.exp(lls[sel]), torch.exp(lsf[sel]), torch.exp(lsn[sel])
        Xs = Xn[:, None].expand(R, T, n, 3).reshape(R * T, n, 3)
        ys_ = Yn.permute(0, 2, 1).reshape(R * T, n)
        d = torch.cdist(Xs / ls[:, None], Xs / ls[:, None]); s5 = 5 ** 0.5 * d
        Kk = sf[:, None, None] * (1 + s5 + 5 / 3 * d ** 2) * torch.exp(-s5) + (sn[:, None, None] + 1e-10) * eye
        a = torch.cholesky_solve(ys_[..., None], torch.linalg.cholesky(Kk))
        Xq = Xen[:, None].expand(R, T, m, 3).reshape(R * T, m, 3)
        d2 = torch.cdist(Xq / ls[:, None], Xs / ls[:, None]); s5 = 5 ** 0.5 * d2
        Ks = sf[:, None, None] * (1 + s5 + 5 / 3 * d2 ** 2) * torch.exp(-s5)
        mu = (Ks @ a).squeeze(-1).reshape(R, T, m).permute(0, 2, 1)
        return mu * ys + ym


def mlp_batch(Xtr, Ytr, Xte, width=64, depth=3, seeds=5, epochs=3000, lr=3e-3):
    """R 개 부분집합 × 시드 5 개 MLP 를 한꺼번에 학습 → 시드별 예측 (R, 시드, m, T), 정규화 공간."""
    dev, dt = Xtr.device, torch.float32
    R, n, _ = Xtr.shape; T = Ytr.shape[-1]
    Xl, xm, xs = _prep_x(Xtr.to(torch.float64))
    X = ((Xl - xm) / xs).to(dt)
    L = Ytr.to(torch.float64); ym, ys = L.mean(1, keepdim=True), L.std(1, keepdim=True, unbiased=False) + 1e-9
    Y = ((L - ym) / ys).to(dt)
    B = R * seeds
    XB = X[:, None].expand(R, seeds, n, 3).reshape(B, n, 3)
    YB = Y[:, None].expand(R, seeds, n, T).reshape(B, n, T)
    Ws, bs = [], []
    d_in = 3
    gens = [torch.Generator(device="cpu").manual_seed(1000 + s) for s in range(seeds)]
    for li in range(depth + 1):
        d_out = T if li == depth else width
        k = 1 / d_in ** 0.5
        w = torch.stack([(torch.rand(d_in, d_out, generator=gens[s]) * 2 - 1) * k for s in range(seeds)])
        b = torch.stack([(torch.rand(d_out, generator=gens[s]) * 2 - 1) * k for s in range(seeds)])
        Ws.append(w[None].expand(R, seeds, d_in, d_out).reshape(B, d_in, d_out).clone().to(dev).requires_grad_())
        bs.append(b[None].expand(R, seeds, d_out).reshape(B, 1, d_out).clone().to(dev).requires_grad_())
        d_in = d_out

    def f(Z):
        for li in range(depth + 1):
            Z = torch.baddbmm(bs[li], Z, Ws[li])
            if li < depth:
                Z = torch.nn.functional.silu(Z)
        return Z

    opt = torch.optim.AdamW(Ws + bs, lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=1e-5)
    for _ in range(epochs):
        opt.zero_grad()
        ((f(XB) - YB) ** 2).mean((1, 2)).sum().backward(); opt.step(); sch.step()
    with torch.no_grad():
        Xe = Xte.to(torch.float64).clone()
        Z = ((Xe[None] - xm) / xs).to(dt)
        Z = Z[:, None].expand(R, seeds, *Z.shape[1:]).reshape(B, *Z.shape[1:])
        P = f(Z).reshape(R, seeds, -1, T).to(torch.float64)
        return P * ys[:, None] + ym[:, None]


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def load():
    df = pd.read_csv(DATA / "t2.csv", encoding="utf-8-sig")
    ho = pd.read_csv(DATA / "h2.csv", encoding="utf-8-sig")
    return df, ho


def run(out, rep=200, quick=False, ns=NS):
    dev = pick_device()
    df, ho = load()
    Xp = torch.tensor(df[XC].to_numpy(float), dtype=torch.float64, device=dev)
    Yp = torch.tensor(df[TG].to_numpy(float), dtype=torch.float64, device=dev)
    Xh = torch.tensor(ho[XC].to_numpy(float), dtype=torch.float64, device=dev)
    Yh = ho[TG].to_numpy(float)
    rng = np.random.default_rng(16)
    epochs = 300 if quick else 3000
    print(f"\n[4] 데이터 양 결정 실험: 학습 수 {ns}, 반복 {rep}, GP(배치) vs MLP 64×3 × 시드 5(배치), 장치 {dev}")
    print(f"{'n':>4}{'모델':>10}{'RMSE(정규화) 중앙':>18}{'모델 수':>9}{'초':>8}")
    npz, times = {}, []
    t_all = time.time()
    for n in ns:
        R = 1 if n == len(df) else rep
        idx = np.stack([np.arange(len(df)) if R == 1 else np.sort(rng.choice(len(df), n, replace=False)) for _ in range(R)])
        npz[f"idx_n{n}"] = idx
        it = torch.tensor(idx, device=dev)
        Xs, Ys = Xp[it], Yp[it]
        for name, fn, nmod in (("GP", lambda: gp_batch(Xs, Ys, Xh), R * len(TG)), ("MLP", lambda: mlp_batch(Xs, Ys, Xh, epochs=epochs), R * 5)):
            sync(dev); t0 = time.time()
            P = fn().cpu().numpy()
            sync(dev); sec = time.time() - t0
            npz[f"{name}_n{n}"] = P
            Pm = P if name == "GP" else P.mean(1)
            rmse = np.sqrt(((Pm - Yh[None]) ** 2).mean((1, 2)))
            times.append({"n": n, "모델": name, "반복": R, "모델수": nmod, "초": round(sec, 2)})
            print(f"{n:>4}{name:>10}{np.median(rmse):>18.4f}{nmod:>9}{sec:>8.1f}", flush=True)
    np.savez_compressed(out / "precision_preds.npz", **npz)
    tot = round(time.time() - t_all, 1)
    (out / "precision_times.json").write_text(json.dumps({"장치": str(dev), "반복": rep, "MLP_epochs": epochs, "학습풀": len(df),
                                                         "홀드아웃": len(ho), "표": times, "합계_초": tot,
                                                         "모델수_합계": int(sum(t["모델수"] for t in times))}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  [4] 합계 {tot}초, 학습한 모델 {sum(t['모델수'] for t in times)}개")

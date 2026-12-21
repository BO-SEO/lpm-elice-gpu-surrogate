"""[1] 1차 데이터셋 PyTorch MLP 5시드 앙상블 vs sklearn GP — v2(가명화·정규화 입력).

v1(elice_gpu_run/gpu_train.py)과 같은 계산: 80/20 분할(시드 42), 5-fold(시드 0), 학습에 안 쓴 검증 8건.
모델: 다중 출력 MLP 64-64-64 SiLU, Adam + 코사인, 6000 epoch, 5시드 평균 / GP: StandardScaler + RBF + White, normalize_y.
입력 x1..x3, 출력 y1..y5 는 반출 전에 평균 0·표준편차 1 로 정규화되어 있다. 두 모델 모두 안에서 다시 표준화하므로 결과는 v1 과 같다.
여기서는 R²(정규화 = 원래 단위와 같음)와 정규화 MAE 만 찍고, 예측값을 preds_1.npz 로 남긴다. 원래 단위 MAE·구간별 MAE 는 내부 restore_score.py.
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from gp_torch import pick_device

warnings.filterwarnings("ignore")

FEATURES = ["x1", "x2", "x3"]
TARGETS = ["y1", "y2", "y3", "y4", "y5"]
SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 6000
DEV = pick_device()


def fit_mlp(Xtr, Ytr, seed, epochs=EPOCHS):
    xm, xs = Xtr.mean(0), Xtr.std(0) + 1e-9
    ym, ys = Ytr.mean(0), Ytr.std(0) + 1e-9
    X = torch.tensor((Xtr - xm) / xs, dtype=torch.float32, device=DEV)
    Y = torch.tensor((Ytr - ym) / ys, dtype=torch.float32, device=DEV)
    torch.manual_seed(seed)
    net = torch.nn.Sequential(
        torch.nn.Linear(X.shape[1], 64), torch.nn.SiLU(),
        torch.nn.Linear(64, 64), torch.nn.SiLU(),
        torch.nn.Linear(64, 64), torch.nn.SiLU(),
        torch.nn.Linear(64, Y.shape[1])).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=1e-5)
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(net(X), Y)
        loss.backward(); opt.step(); sch.step()

    def predict(Xnew):
        with torch.no_grad():
            z = torch.tensor((Xnew - xm) / xs, dtype=torch.float32, device=DEV)
            return net(z).cpu().numpy() * ys + ym
    return predict


def ensemble(Xtr, Ytr, epochs=EPOCHS):
    fs = [fit_mlp(Xtr, Ytr, s, epochs) for s in SEEDS]
    return lambda Xn: np.mean([f(Xn) for f in fs], axis=0)


def gp_fit(Xtr, ytr):
    m = make_pipeline(StandardScaler(), GaussianProcessRegressor(
        C(1) * RBF([1, 1, 1]) + WhiteKernel(1e-3), normalize_y=True, n_restarts_optimizer=3, random_state=0))
    return m.fit(Xtr, ytr)


def metrics(Y, P):
    return {t: (float(r2_score(Y[:, i], P[:, i])), float(mean_absolute_error(Y[:, i], P[:, i]))) for i, t in enumerate(TARGETS)}


def table(title, rows):
    print(f"\n{title}")
    print(f"{'목표':<8}{'MLP R2':>10}{'MAE(정규화)':>13}{'GP R2':>10}{'MAE(정규화)':>13}")
    for t in TARGETS:
        (r1, m1), (r2, m2) = rows["mlp"][t], rows["gp"][t]
        print(f"{t:<8}{r1:>10.4f}{m1:>13.4f}{r2:>10.4f}{m2:>13.4f}")


def main(train_path, val_path, out_dir):
    print(f"장치: {DEV} | torch {torch.__version__} | CUDA 사용 가능: {torch.cuda.is_available()}")
    if DEV.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    tr = pd.read_csv(train_path, encoding="utf-8-sig")
    va = pd.read_csv(val_path, encoding="utf-8-sig")
    X, Y = tr[FEATURES].values, tr[TARGETS].values
    Xv, Yv = va[FEATURES].values, va[TARGETS].values
    out = {"device": str(DEV), "gpu": torch.cuda.get_device_name(0) if DEV.type == "cuda" else None,
           "torch": torch.__version__, "epochs": EPOCHS, "seeds": SEEDS, "n_train": len(tr), "n_val": len(va), "단위": "정규화"}
    npz = {}

    t0 = time.time()
    ia, ib = train_test_split(np.arange(len(X)), test_size=0.2, random_state=42)
    f = ensemble(X[ia], Y[ia])
    Pm = f(X[ib])
    Pg = np.column_stack([gp_fit(X[ia], Y[ia, i]).predict(X[ib]) for i in range(len(TARGETS))])
    out["split_80_20"] = {"mlp": metrics(Y[ib], Pm), "gp": metrics(Y[ib], Pg), "n_test": len(ib), "sec": round(time.time() - t0, 1)}
    npz.update(split_test_idx=ib, split_mlp=Pm, split_gp=Pg)
    table(f"[1] 80/20 분할 (학습 {len(ia)} / 시험 {len(ib)}, 시드 42) — {time.time() - t0:.0f}초", out["split_80_20"])

    t0 = time.time()
    Pm, Pg = np.zeros_like(Y), np.zeros_like(Y)
    for a, b in KFold(5, shuffle=True, random_state=0).split(X):
        Pm[b] = ensemble(X[a], Y[a])(X[b])
        for i in range(len(TARGETS)):
            Pg[b, i] = gp_fit(X[a], Y[a, i]).predict(X[b])
    out["cv5"] = {"mlp": metrics(Y, Pm), "gp": metrics(Y, Pg), "sec": round(time.time() - t0, 1)}
    npz.update(cv_mlp=Pm, cv_gp=Pg)
    table(f"[1] 5-fold 교차검증 (n={len(X)}) — {time.time() - t0:.0f}초", out["cv5"])

    t0 = time.time()
    f = ensemble(X, Y)
    Pv = f(Xv)
    Pvg = np.column_stack([gp_fit(X, Y[:, i]).predict(Xv) for i in range(len(TARGETS))])
    out["val_new"] = {"mlp": metrics(Yv, Pv), "gp": metrics(Yv, Pvg), "sec": round(time.time() - t0, 1)}
    npz.update(val_mlp=Pv, val_gp=Pvg)
    table(f"[1] 검증 {len(Xv)} 건 (학습에 쓰지 않음, 학습 {len(X)} 행 전체) — {time.time() - t0:.0f}초", out["val_new"])

    np.savez_compressed(os.path.join(out_dir, "preds_1.npz"), **npz)
    with open(os.path.join(out_dir, "gpu_results_norm.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    return out

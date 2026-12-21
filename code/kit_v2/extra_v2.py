"""v2 추가 단계 — [5] 재학습·모델 버전 기록, [6] 불확실성 보정(GP σ 대 MLP deep ensemble).

[5] 50형상 전체(t2)로 판 응력 9개 GP(TorchGP)를 다시 학습하고, 학습한 모델의 버전 기록을 model_version.json 으로 남긴다.
    기록 형식은 분석/앨리스_실행/model_version_schema.md (lpm.model_version/1). 원래 단위 지표·내부 원본 해시는 내부 restore_score.py 가 덧붙인다.
[6] 예측 구간이 실제 오차를 얼마나 덮는지:
    - 홀드아웃(h2, 학습에 안 쓴 NFX 13형상 × 응력 9 = 117값): 50형상 전체로 학습한 GP σ, MLP 앙상블(시드 5·20) 표준편차
    - 5-fold(50형상 × 9 = 450값, 분할 시드 0): 같은 방법
    z = (실제 − 예측 평균) / σ. 정규화(log y 의 아핀 변환) 공간에서 계산해도 z 는 원래 log 공간과 같다.
    정규분포 기대: |z|≤1 68.3 %, |z|≤2 95.4 %. z 표준편차가 1 보다 크면 σ 가 좁다(과신). 보정 배수 = |z| 의 95.4 % 분위 ÷ 2.
"""
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

from gp_torch import TorchGP, pick_device

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
XC = ["x1", "x2", "x3"]
TG9 = [f"y{i}" for i in range(1, 10)]


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def code_hash():
    files = sorted(HERE.glob("*.py")) + [HERE / "config.json"]
    per = {p.name: sha256(p) for p in files if p.exists()}
    h = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in per.items()).encode()).hexdigest()
    return per, h


def mlp_members(X, Y, Xq, seeds, width=64, depth=3, epochs=3000, dev=None):
    """[3] 의 mlp_multi 와 같은 망을 시드마다 학습 → 예측 (시드, m, T), 정규화 공간."""
    dev = dev or pick_device()
    xm, xs = X.mean(0), X.std(0) + 1e-9
    ym, ys = Y.mean(0), Y.std(0) + 1e-9
    Xt = torch.tensor((X - xm) / xs, dtype=torch.float32, device=dev)
    Yt = torch.tensor((Y - ym) / ys, dtype=torch.float32, device=dev)
    Zq = torch.tensor((Xq - xm) / xs, dtype=torch.float32, device=dev)
    out = []
    for s in seeds:
        torch.manual_seed(s)
        layers, d = [], Xt.shape[1]
        for _ in range(depth):
            layers += [torch.nn.Linear(d, width), torch.nn.SiLU()]; d = width
        net = torch.nn.Sequential(*layers, torch.nn.Linear(d, Yt.shape[1])).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=1e-5)
        for _ in range(epochs):
            opt.zero_grad()
            torch.nn.functional.mse_loss(net(Xt), Yt).backward(); opt.step(); sch.step()
        with torch.no_grad():
            out.append(net(Zq).cpu().numpy() * ys + ym)
    return np.stack(out)


def cover(z):
    z = np.asarray(z, float).ravel()
    a = np.abs(z)
    return {"개수": int(z.size), "|z|≤1_%": round(float(np.mean(a <= 1) * 100), 1), "|z|≤2_%": round(float(np.mean(a <= 2) * 100), 1),
            "z≤2(위+2σ 안)_%": round(float(np.mean(z <= 2) * 100), 1), "z_평균": round(float(z.mean()), 3),
            "z_표준편차": round(float(z.std()), 3), "|z|_최대": round(float(a.max()), 2),
            "보정배수_95.4%": round(float(np.quantile(a, 0.954) / 2), 3)}


def model_version(out, env, cv_norm=None, quick=False):
    """[5] 재학습 → 모델 버전 기록."""
    dev = pick_device()
    t2, h2 = DATA / "t2.csv", DATA / "h2.csv"
    df, ho = pd.read_csv(t2, encoding="utf-8-sig"), pd.read_csv(h2, encoding="utf-8-sig")
    X, Xh = df[XC].to_numpy(float), ho[XC].to_numpy(float)
    print(f"\n[5] 재학습: 50형상 전체로 판 응력 GP {len(TG9)}개 (TorchGP, 장치 {dev}) → 모델 버전 기록")
    t0 = time.time()
    params, hold, PH = {}, {}, []
    for tg in TG9:
        m = TorchGP(iters=60 if quick else 300).fit(X, df[tg].to_numpy(float))
        params[tg] = m.params()
        p = m.predict(Xh); PH.append(p)
        y = ho[tg].to_numpy(float)
        hold[tg] = {"R2": round(float(r2_score(y, p)), 4), "MAE_정규화": round(float(np.mean(np.abs(y - p))), 4)}
    if dev.type == "cuda":
        torch.cuda.synchronize()
    sec = round(time.time() - t0, 1)
    np.savez_compressed(out / "model_holdout_preds.npz", P=np.column_stack(PH))
    pf = out / "model_params.json"
    pf.write_text(json.dumps({"형식": "TorchGP 정규화 공간 하이퍼파라미터, 예측에는 학습 데이터(t2.csv)가 함께 필요", "목표": params},
                             ensure_ascii=False, indent=1), encoding="utf-8")
    per, ch = code_hash()
    now = datetime.now()
    rec = {
        "schema": "lpm.model_version/1",
        "model_name": "lpm_plate_stress_gp",
        "version": f"{now:%Y%m%d_%H%M}-{ch[:8]}",
        "created_at": now.isoformat(timespec="seconds"),
        "task": "retrain",
        "status": "trained",
        "algorithm": "TorchGP ARD Matern 5/2 + 잡음, 입력 log t·표준화, 출력 log y·표준화 (반출 전 변환)",
        "hyperparams": {"iters": 60 if quick else 300, "lr": 0.05, "starts": 3, "seed": 0},
        "data": {"train_file": "t2.csv", "train_sha256": sha256(t2), "n_train": len(df),
                 "holdout_file": "h2.csv", "holdout_sha256": sha256(h2), "n_holdout": len(ho),
                 "features": XC, "targets": TG9, "pseudonymized": True, "normalized": True,
                 "internal_source_sha256": None},
        "code": {"files": per, "code_sha256": ch},
        "env": {k: env.get(k) for k in ("gpu", "gpu_메모리_GiB", "cpu_모델", "cpu_논리코어", "torch", "torch_cuda", "numpy", "sklearn", "python", "OS", "호스트")},
        "device": str(dev),
        "train_seconds": sec,
        "metrics_normalized": {"holdout": hold, "cv5_R2": cv_norm},
        "metrics_original": None,
        "artifact": {"params_file": pf.name, "params_sha256": sha256(pf)},
    }
    (out / "model_version.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  모델 버전 {rec['version']} · 학습 {sec}초 · 홀드아웃 R²(정규화 log 공간) " +
          ", ".join(f"{k} {v['R2']:.3f}" for k, v in hold.items()))
    return rec


def calib(out, quick=False):
    """[6] GP σ 대 MLP deep ensemble 의 예측 구간 적중."""
    dev = pick_device()
    df, ho = pd.read_csv(DATA / "t2.csv", encoding="utf-8-sig"), pd.read_csv(DATA / "h2.csv", encoding="utf-8-sig")
    X, Y = df[XC].to_numpy(float), df[TG9].to_numpy(float)
    Xh, Yh = ho[XC].to_numpy(float), ho[TG9].to_numpy(float)
    ep = 300 if quick else 3000
    iters = 60 if quick else 300
    print(f"\n[6] 불확실성 보정: GP σ 대 MLP 앙상블(시드 5·20), 홀드아웃 117값 + 5-fold 450값, 장치 {dev}")
    t0 = time.time()
    res, npz = {"정규분포_기대": {"|z|≤1_%": 68.3, "|z|≤2_%": 95.4, "z≤2_%": 97.7}}, {}

    # 홀드아웃
    mu = np.zeros_like(Yh); sd = np.zeros_like(Yh)
    for j, tg in enumerate(TG9):
        mu[:, j], sd[:, j] = TorchGP(iters=iters).fit(X, Y[:, j]).predict(Xh, return_std=True)
    E20 = mlp_members(X, Y, Xh, seeds=range(20), epochs=ep, dev=dev)
    npz.update(hold_gp_mu=mu, hold_gp_sd=sd, hold_mlp20=E20)
    res["홀드아웃_117"] = {"GP_σ": cover((Yh - mu) / sd)}
    for M in (5, 20):
        E = E20[:M]
        res["홀드아웃_117"][f"MLP_앙상블{M}"] = cover((Yh - E.mean(0)) / (E.std(0, ddof=1) + 1e-12))
    # 5-fold
    mu = np.zeros_like(Y); sd = np.zeros_like(Y); E5 = np.zeros((5,) + Y.shape)
    for a, b in KFold(5, shuffle=True, random_state=0).split(X):
        for j in range(len(TG9)):
            mu[b, j], sd[b, j] = TorchGP(iters=iters).fit(X[a], Y[a, j]).predict(X[b], return_std=True)
        E5[:, b] = mlp_members(X[a], Y[a], X[b], seeds=range(5), epochs=ep, dev=dev)
    npz.update(cv_gp_mu=mu, cv_gp_sd=sd, cv_mlp5=E5)
    res["5fold_450"] = {"GP_σ": cover((Y - mu) / sd), "MLP_앙상블5": cover((Y - E5.mean(0)) / (E5.std(0, ddof=1) + 1e-12))}
    if dev.type == "cuda":
        torch.cuda.synchronize()
    res["초"] = round(time.time() - t0, 1)
    res["장치"] = str(dev)
    np.savez_compressed(out / "calib_preds.npz", **npz)
    (out / "calib_norm.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for k in ("홀드아웃_117", "5fold_450"):
        for mname, c in res[k].items():
            print(f"  {k:<10}{mname:<14} |z|≤1 {c['|z|≤1_%']:5.1f} %  |z|≤2 {c['|z|≤2_%']:5.1f} %  z 표준편차 {c['z_표준편차']:.2f}  보정배수 {c['보정배수_95.4%']:.2f}")
    print(f"  [6] {res['초']}초")
    return res

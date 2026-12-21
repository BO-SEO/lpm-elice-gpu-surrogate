"""MLP 앙상블 5 자체의 시드 흔들림 점검 (12/21, baseline_compare_ml.py 후속).

baseline_compare_ml.py 는 MLP 앙상블을 시드 묶음 하나(판 응력 1000~1004, 100행 0~4)로만 돌렸다.
여기서는 시드 묶음을 바꿔(판 응력 10묶음: 1000~1004, 2000~2004, ..., 10000~10004 / 100행 3묶음: 0~4, 100~104, 200~204)
같은 분할, 같은 전처리, 같은 고정 설정으로 다시 돌리고, GP 와 두 모델 조합도 함께 본다.
  - 판 응력: 5-fold(KFold 5, shuffle, 시드 0) MAPE, 외삽(t 하위 20 %, t 상위 20 %), 78 판정(50형상 학습 → NFX 13형상 × 시나리오 6).
  - 조합: GP 와 MLP 앙상블 평균, 두 예측 중 큰 값(보수 쪽).
  - 100행: 5-fold MAE 만 (외삽은 시간 때문에 뺌).
GP 는 결정론적이라 한 번만 맞춘다. CPU 전용. 결과 out/nfx/mlp_ens_seed_repeat.json.
쓰는 법: python -X utf8 분석/mlp_ens_seed_repeat.py   (약 15~20분)
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error as mae

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "분석"))
import baseline_compare_ml as BC   # 같은 분할, 홀드아웃, 판정식, 100행 MLP 정의를 그대로 쓴다

S1, PM, O, PGU = BC.S1, BC.PM, BC.O, BC.PGU
NX = BC.NX
DEV = torch.device("cpu")
torch.set_num_threads(BC.TORCH_THREADS)
BASES50 = [1000 * i for i in range(1, 11)]
BASES100 = [0, 100, 200]


def mlp_batch_seeded(Xtr, Ytr, Xte, base, width=64, depth=3, seeds=5, epochs=3000, lr=3e-3):
    """precision_gpu.mlp_batch 와 같은 식, 초기값 시드만 base + s 로 바꿀 수 있게 한 것 (R=1)."""
    dt = torch.float32
    Xtr = torch.tensor(np.asarray(Xtr, float), dtype=torch.float64)[None]
    Ytr = torch.tensor(np.asarray(Ytr, float), dtype=torch.float64)[None]
    Xte = torch.tensor(np.asarray(Xte, float), dtype=torch.float64)
    R, n, _ = Xtr.shape; T = Ytr.shape[-1]
    Xl, xm, xs = PGU._prep_x(Xtr)
    X = ((Xl - xm) / xs).to(dt)
    L = torch.log(Ytr); ym, ys = L.mean(1, keepdim=True), L.std(1, keepdim=True, unbiased=False) + 1e-9
    Y = ((L - ym) / ys).to(dt)
    B = R * seeds
    XB = X[:, None].expand(R, seeds, n, 3).reshape(B, n, 3)
    YB = Y[:, None].expand(R, seeds, n, T).reshape(B, n, T)
    Ws, bs = [], []
    d_in = 3
    gens = [torch.Generator(device="cpu").manual_seed(base + s) for s in range(seeds)]
    for li in range(depth + 1):
        d_out = T if li == depth else width
        k = 1 / d_in ** 0.5
        w = torch.stack([(torch.rand(d_in, d_out, generator=gens[s]) * 2 - 1) * k for s in range(seeds)])
        b = torch.stack([(torch.rand(d_out, generator=gens[s]) * 2 - 1) * k for s in range(seeds)])
        Ws.append(w[None].expand(R, seeds, d_in, d_out).reshape(B, d_in, d_out).clone().requires_grad_())
        bs.append(b[None].expand(R, seeds, d_out).reshape(B, 1, d_out).clone().requires_grad_())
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
        Xe = Xte.clone(); Xe[:, 0] = torch.log(Xe[:, 0])
        Z = ((Xe[None] - xm) / xs).to(dt)
        Z = Z[:, None].expand(R, seeds, *Z.shape[1:]).reshape(B, *Z.shape[1:])
        P = f(Z).reshape(R, seeds, -1, T).to(torch.float64)
        return torch.exp(P * ys[:, None] + ym[:, None]).mean(1).numpy()[0]


def gp_fit_pred(Xtr, Ytr, Xte):
    return np.stack([clone(BC.FIXED50["GP(log)"]()).fit(Xtr, Ytr[:, j]).predict(Xte) for j in range(Ytr.shape[1])], axis=1)


def mape(Y, P):
    return float(np.mean(np.abs(P - Y) / Y * 100))


def part50():
    df = pd.concat([pd.read_csv(NX / f, encoding="utf-8-sig") for f in PM.TRAIN], ignore_index=True)
    X = df[S1.X_COLS].to_numpy(float); Y = df[O.TG].to_numpy(float)
    folds = list(BC.OUTER.split(X))
    ext = {"t 하위 20 %": X[:, 0] <= np.quantile(X[:, 0], 0.2), "t 상위 20 %": X[:, 0] >= np.quantile(X[:, 0], 0.8)}
    hold, Xh, Yh = BC.holdout()
    m13 = np.ones(len(hold), bool)
    # GP (한 번)
    g_oof = np.zeros_like(Y)
    for tr, te in folds:
        g_oof[te] = gp_fit_pred(X[tr], Y[tr], X[te])
    g_ext = {k: gp_fit_pred(X[~m], Y[~m], X[m]) for k, m in ext.items()}
    g_h = gp_fit_pred(X, Y, Xh)
    combos = {"MLP 앙상블 5": lambda g, e: e, "GP 와 앙상블 평균": lambda g, e: (g + e) / 2, "GP 와 앙상블 중 큰 값": lambda g, e: np.maximum(g, e)}
    rows = []
    gp_row = {"cv_MAPE_%": mape(Y, g_oof), **{f"외삽_{k}_MAPE_%": mape(Y[m], g_ext[k]) for k, m in ext.items()}, **BC.judge(Yh, g_h, m13)}
    for base in BASES50:
        t0 = time.perf_counter()
        e_oof = np.zeros_like(Y)
        for tr, te in folds:
            e_oof[te] = mlp_batch_seeded(X[tr], Y[tr], X[te], base)
        e_ext = {k: mlp_batch_seeded(X[~m], Y[~m], X[m], base) for k, m in ext.items()}
        e_h = mlp_batch_seeded(X, Y, Xh, base)
        for nm, fn in combos.items():
            rows.append({"시드묶음": f"{base}~{base + 4}", "모델": nm, "cv_MAPE_%": mape(Y, fn(g_oof, e_oof)),
                         **{f"외삽_{k}_MAPE_%": mape(Y[m], fn(g_ext[k], e_ext[k])) for k, m in ext.items()},
                         **BC.judge(Yh, fn(g_h, e_h), m13)})
        print(f"  [판 응력] 시드 묶음 {base} ({time.perf_counter() - t0:.0f} s)", flush=True)
    r = pd.DataFrame(rows)
    summ = {}
    for nm in combos:
        q = r[r["모델"] == nm]
        summ[nm] = {c: {"최소": float(q[c].min()), "중앙": float(q[c].median()), "최대": float(q[c].max())}
                    for c in ["cv_MAPE_%", "외삽_t 하위 20 %_MAPE_%", "외삽_t 상위 20 %_MAPE_%", "정답률_%", "위험오판(불합격→합격)", "보수오판(합격→불합격)", "지배응력_MAPE_%"]}
        summ[nm]["위험오판_0인_묶음"] = f"{int((q['위험오판(불합격→합격)'] == 0).sum())}/{len(q)}"
    return {"GP(log)": gp_row, "묶음별": rows, "요약(10묶음)": summ}


def part100():
    d = pd.read_csv(NX / "dataset_all.csv", encoding="utf-8-sig")
    X = d[["tb_mm", "tf_mm", "a_y_g"]].to_numpy(float); Y = d[list(BC.T100.values())].to_numpy(float)
    near = np.abs(X[:, 2] - BC.KNOT) <= 0.012
    out = []
    for base in BASES100:
        t0 = time.perf_counter()
        oof = np.zeros_like(Y)
        for tr, te in BC.OUTER.split(X):
            fs = [BC.fit_mlp100(X[tr], Y[tr], base + s) for s in range(5)]
            oof[te] = np.mean([f(X[te]) for f in fs], axis=0)
        out.append({"시드묶음": f"{base}~{base + 4}", **{t: {"MAE": mae(Y[:, j], oof[:, j]), "MAE_전환근처": mae(Y[near, j], oof[near, j])}
                                                      for j, t in enumerate(BC.T100)}})
        print(f"  [100행] 시드 묶음 {base} ({time.perf_counter() - t0:.0f} s)", flush=True)
    return out


def main():
    t_all = time.time()
    r50 = part50()
    r100 = part100()
    out = {"설정": {"장치": "CPU", "판응력_시드묶음": [f"{b}~{b + 4}" for b in BASES50], "100행_시드묶음": [f"{b}~{b + 4}" for b in BASES100],
                  "epoch": {"판응력": 3000, "100행": BC.EP100}, "분할": "KFold(5, shuffle, 시드 0)", "실행일": time.strftime("%Y-%m-%d %H:%M")},
           "판응력50": r50, "100행": r100, "총_실행_초": round(time.time() - t_all, 1)}
    (NX / "mlp_ens_seed_repeat.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("\nGP", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r50["GP(log)"].items()})
    for nm, s in r50["요약(10묶음)"].items():
        print(nm, json.dumps(s, ensure_ascii=False))
    for row in r100:
        print(row["시드묶음"], {t: round(v["MAE"], 3) for t, v in row.items() if t != "시드묶음"})
    print(f"총 {out['총_실행_초']} s")


if __name__ == "__main__":
    main()

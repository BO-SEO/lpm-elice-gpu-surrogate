"""모델 비교군 확장 (12/21, 선생님 요청: 다른 모델과 얼마나 차이 나는가, GP 와 MLP 앙상블 선정이 맞는가).

기존 비교(baseline_compare.py: 선형, 2차·3차 RSM, 두 구간 선형, GP)와 78 판정(perf_metrics.py, review_extra.py)에
랜덤 포레스트, 그래디언트 부스팅(xgboost 미설치 → sklearn HistGradientBoosting), SVR(RBF), kNN, 단일 MLP, MLP 앙상블 5 를 더한다.
기존 결과 파일은 건드리지 않고 out/nfx/baseline_compare_ml.json 만 새로 쓴다. 새 해석 없음, CPU 전용(GPU 를 숨기고 돈다).

데이터 두 묶음
  (1) 100행 (dataset_all.csv, 입력 tb, tf, a_y): 목표 4개는 baseline_compare.py 와 같다.
      같은 5-fold(KFold 5, shuffle, 시드 0), 같은 정규화(입력 StandardScaler), 전환 근처 |a_y − 0.0571| ≤ 0.012 g (27점).
  (2) 판 응력 50형상 (lhs30 + al10 + al2, 입력 t, bs, rib): 목표 9개(케이스 A, C, E × 앞받침, 뒤받침, 뒤발판 1t 평가응력).
      새 모델은 GP_log 와 같은 전처리(입력 log t, 표준화, 출력 log y)로 감싼다. 5-fold 는 KFold 5, shuffle, 시드 0.
      78 판정: 50형상 전체로 학습 → 학습에 안 쓴 NFX 13형상 × 시나리오 6 (review_extra.accuracy 와 같은 식).
공정성
  - 새 모델의 하이퍼파라미터는 바깥 학습 폴드 안에서만 안쪽 5-fold(시드 1) 그리드 탐색으로 고른다(평가 폴드 누설 없음, 점수 = 원 단위 MAE).
  - GP 의 커널 하이퍼파라미터는 학습 폴드 안의 주변우도 최대화로 정해져 평가 폴드를 보지 않는다.
  - MLP 앙상블은 기존 정의 그대로 고정 설정이다(100행: gpu_train.fit_mlp 와 같은 64×3 SiLU, Adam, 코사인, 6000 epoch, 시드 0~4 평균,
    판 응력: precision_gpu.mlp_batch 64×3 SiLU, AdamW, 3000 epoch, 시드 5 평균). 이 데이터로 튜닝하지 않았다.
  - 단일 MLP 는 sklearn MLPRegressor(lbfgs, 안쪽 CV 튜닝, 시드 0)를 쓰고, 고른 설정으로 시드 1~4 를 더 돌려 시드 흔들림을 함께 남긴다.
외삽 시험: 끝 구간 약 20 % 를 빼고 학습(하이퍼파라미터도 남은 점 안에서 다시 고름) → 뺀 점 예측.
  100행: a_y 상위 20 %(전부 바퀴가 뜬 구간), tb 하위 20 %(얇은 쪽).  판 응력: t 하위 20 %(얇은 쪽), t 상위 20 %.
시간: 전체 데이터 기준 튜닝 포함 학습 시간, 고른 설정으로 1회 학습 시간, 1형상 예측 시간(목표 전부 합, 50회 평균).
쓰는 법: python -X utf8 분석/baseline_compare_ml.py          (약 10~20분, CPU)
         python -X utf8 분석/baseline_compare_ml.py --quick  (작동 점검용 축소판, 결과 파일 이름 뒤 _quick)
         python -X utf8 분석/baseline_compare_ml.py --fig    (결과 JSON 으로 그림만 다시: 분석/그림/fig_모델비교_근거.png)
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""            # CPU 고정 (이 PC 에 GPU 가 있어도 쓰지 않는다)
os.environ.setdefault("OMP_NUM_THREADS", "1")      # 병렬 그리드 탐색과 모델 내부 스레드가 겹치지 않게

import json, platform, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error as mae, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures, StandardScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[1]
for p in ("분석", "tools", "분석/앨리스_실행/elice_gpu_run"):
    sys.path.insert(0, str(HERE / p))
import surr1 as S1
import perf_metrics as PM
import opt1 as O
import precision_gpu as PGU

NX = HERE / "out" / "nfx"
QUICK = "--quick" in sys.argv
OUT = NX / ("baseline_compare_ml_quick.json" if QUICK else "baseline_compare_ml.json")
DEV = torch.device("cpu")
TORCH_THREADS = 4
torch.set_num_threads(TORCH_THREADS)
INNER = KFold(5, shuffle=True, random_state=1)
OUTER = KFold(5, shuffle=True, random_state=0)
EP100 = 300 if QUICK else 6000
EP50 = 300 if QUICK else 3000
REPS_PRED = 50

# ---------------------------------------------------------------- 모델 정의
KNOT = 0.0571


def gp100():   # baseline_compare.py 의 gp() 와 같다
    return make_pipeline(StandardScaler(), GaussianProcessRegressor(C(1) * RBF([1, 1, 1]) + WhiteKernel(1e-3), normalize_y=True,
                                                                    n_restarts_optimizer=2, random_state=0))


def poly(k):
    return make_pipeline(PolynomialFeatures(k), StandardScaler(), LinearRegression())


class TwoRegime:   # baseline_compare.py 와 같다
    def fit(self, X, y):
        self.m = [LinearRegression().fit(X[s], y[s]) if s.sum() >= 4 else None for s in (X[:, 2] <= KNOT, X[:, 2] > KNOT)]
        self.f = LinearRegression().fit(X, y); return self

    def predict(self, X):
        p = np.zeros(len(X)); lo = X[:, 2] <= KNOT
        for s, m in ((lo, self.m[0]), (~lo, self.m[1])):
            if s.any():
                p[s] = (m or self.f).predict(X[s])
        return p


def ttr(est):
    return TransformedTargetRegressor(regressor=est, transformer=StandardScaler())


# 새 모델: (기본 추정기, 그리드). 키는 추정기 기준.
NEW = {
    "랜덤 포레스트": (lambda: RandomForestRegressor(300, random_state=0, n_jobs=1),
                {"max_features": [1, 2, 3], "min_samples_leaf": [1, 2, 4]}),
    "그래디언트 부스팅": (lambda: HistGradientBoostingRegressor(random_state=0, early_stopping=False),
                  {"learning_rate": [0.05, 0.1], "max_iter": [300, 1000], "max_leaf_nodes": [4, 8], "min_samples_leaf": [2, 4, 8]}),
    "SVR": (lambda: ttr(SVR()),
            {"regressor__C": [0.1, 1, 10, 100, 1000], "regressor__gamma": ["scale", 0.1, 0.3, 1, 3], "regressor__epsilon": [0.001, 0.01, 0.1]}),
    "kNN": (lambda: KNeighborsRegressor(),
            {"n_neighbors": list(range(1, 11)), "weights": ["uniform", "distance"], "p": [1, 2]}),
    "단일 MLP": (lambda: ttr(MLPRegressor(solver="lbfgs", max_iter=5000, random_state=0)),
               {"regressor__hidden_layer_sizes": [(32, 32), (64, 64, 64)], "regressor__activation": ["relu", "tanh"],
                "regressor__alpha": [1e-4, 1e-2]}),
}
if QUICK:
    NEW = {k: (f, {g: v[:1] for g, v in grid.items()}) for k, (f, grid) in NEW.items()}
SEEDS_MLP = [0, 1, 2, 3, 4]


def tuned(wrap, prefix, base, grid):
    return GridSearchCV(wrap(base()), {prefix + k: v for k, v in grid.items()}, cv=INNER, scoring="neg_mean_absolute_error", n_jobs=-1)


def wrap100(est):
    return Pipeline([("sc", StandardScaler()), ("m", est)])


def wrap50(est):   # GP_log 와 같은 전처리
    return S1.LogY(Pipeline([("lt", FunctionTransformer(S1.logt)), ("sc", StandardScaler()), ("m", est)]))


FIXED100 = {"선형": lambda: LinearRegression(), "2차 RSM": lambda: poly(2), "3차 RSM": lambda: poly(3), "두 구간 선형": TwoRegime, "GP": gp100}
_s1 = S1.models()
FIXED50 = {"선형": lambda: clone(_s1["선형"]), "2차 RSM(log)": lambda: clone(_s1["RSM2_log"]), "GP(log)": lambda: clone(_s1["GP_log"])}


# ---------------------------------------------------------------- MLP 앙상블 (CPU)
def fit_mlp100(Xtr, Ytr, seed):
    """gpu_train.fit_mlp 와 같은 식 (장치만 CPU)."""
    xm, xs = Xtr.mean(0), Xtr.std(0) + 1e-9
    ym, ys = Ytr.mean(0), Ytr.std(0) + 1e-9
    X = torch.tensor((Xtr - xm) / xs, dtype=torch.float32, device=DEV)
    Y = torch.tensor((Ytr - ym) / ys, dtype=torch.float32, device=DEV)
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.SiLU(), torch.nn.Linear(64, 64), torch.nn.SiLU(),
                              torch.nn.Linear(64, 64), torch.nn.SiLU(), torch.nn.Linear(64, Y.shape[1])).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EP100, eta_min=1e-5)
    for _ in range(EP100):
        opt.zero_grad(); loss = torch.nn.functional.mse_loss(net(X), Y); loss.backward(); opt.step(); sch.step()

    def predict(Xn):
        with torch.no_grad():
            return net(torch.tensor((Xn - xm) / xs, dtype=torch.float32, device=DEV)).numpy() * ys + ym
    return predict


class Ens100:
    def fit(self, X, Y):
        self.fs = [fit_mlp100(X, Y, s) for s in SEEDS_MLP]; return self

    def predict(self, X):
        return np.mean([f(X) for f in self.fs], axis=0)

    def members(self, X):
        return [f(X) for f in self.fs]


class Ens50:
    """precision_gpu.mlp_batch 를 R=1, CPU 로. 예측할 점을 학습 때 같이 넘겨야 해서 fit 에 X 만 저장하고 predict 때 학습한다."""
    def fit(self, X, Y):
        self.X, self.Y = np.asarray(X, float), np.asarray(Y, float); return self

    def predict(self, Xn):
        t = lambda a: torch.tensor(np.asarray(a, float), dtype=torch.float64, device=DEV)
        return PGU.mlp_batch(t(self.X)[None], t(self.Y)[None], t(Xn), epochs=EP50).numpy()[0]


# ---------------------------------------------------------------- 한 분할 학습·예측
def run_split(kind, Xtr, Ytr, Xte, timing=False):
    """kind '100' 또는 '50'. 반환 pred {모델: (m, T)}, extra {시드 변형 등}, info {시간, 고른 설정}."""
    wrap, prefix = (wrap100, "m__") if kind == "100" else (wrap50, "est__m__")
    fixed = FIXED100 if kind == "100" else FIXED50
    T = Ytr.shape[1]
    pred, info = {}, {}
    extra = {"단일 MLP 시드": {s: np.zeros((len(Xte), T)) for s in SEEDS_MLP}}
    for nm, mk in fixed.items():
        P = np.zeros((len(Xte), T)); tf = tp = 0.0
        for j in range(T):
            t0 = time.perf_counter(); m = mk().fit(Xtr, Ytr[:, j]); tf += time.perf_counter() - t0
            P[:, j] = m.predict(Xte)
            if timing:
                tp += tpred(m.predict, Xte[:1])
        pred[nm] = P
        info[nm] = {"튜닝포함_학습_초": None, "1회_학습_초": round(tf, 3), "1형상_예측_초": tp if timing else None}
    for nm, (base, grid) in NEW.items():
        P = np.zeros((len(Xte), T)); tt = tf = tp = 0.0; params = []
        for j in range(T):
            t0 = time.perf_counter(); g = tuned(wrap, prefix, base, grid).fit(Xtr, Ytr[:, j]); tt += time.perf_counter() - t0
            P[:, j] = g.predict(Xte)
            params.append({k.replace(prefix, ""): (list(v) if isinstance(v, tuple) else v) for k, v in g.best_params_.items()})
            if timing:
                b = clone(g.best_estimator_); t0 = time.perf_counter(); b.fit(Xtr, Ytr[:, j]); tf += time.perf_counter() - t0
                tp += tpred(b.predict, Xte[:1])
            if nm == "단일 MLP":
                extra["단일 MLP 시드"][0][:, j] = P[:, j]
                for s in SEEDS_MLP[1:]:
                    b = clone(g.best_estimator_).set_params(**{prefix + "regressor__random_state": s})
                    extra["단일 MLP 시드"][s][:, j] = b.fit(Xtr, Ytr[:, j]).predict(Xte)
        pred[nm] = P
        info[nm] = {"튜닝포함_학습_초": round(tt, 3), "1회_학습_초": round(tf, 3) if timing else None,
                    "1형상_예측_초": tp if timing else None, "고른_설정(목표별)": params}
    # MLP 앙상블 5 (다중 출력, 고정 설정)
    E = Ens100() if kind == "100" else Ens50()
    t0 = time.perf_counter()
    if kind == "100":
        E.fit(Xtr, Ytr); tf = time.perf_counter() - t0
        pred["MLP 앙상블 5"] = E.predict(Xte)
        extra["앙상블 구성망"] = E.members(Xte)
        tp = tpred(E.predict, Xte[:1]) if timing else None
    else:
        E.fit(Xtr, Ytr); pred["MLP 앙상블 5"] = E.predict(Xte); tf = time.perf_counter() - t0   # 학습이 predict 안에서 일어남
        tp = None   # 이 구현은 예측 점을 학습과 함께 넘기므로 1형상 예측 시간을 따로 잴 수 없다
    info["MLP 앙상블 5"] = {"튜닝포함_학습_초": None, "1회_학습_초": round(tf, 3), "1형상_예측_초": tp}
    return pred, extra, info


def tpred(fn, x1):
    fn(x1)
    t0 = time.perf_counter()
    for _ in range(REPS_PRED):
        fn(x1)
    return (time.perf_counter() - t0) / REPS_PRED


ORDER100 = ["선형", "2차 RSM", "3차 RSM", "두 구간 선형", "랜덤 포레스트", "그래디언트 부스팅", "SVR", "kNN", "단일 MLP", "MLP 앙상블 5", "GP"]
ORDER50 = ["선형", "2차 RSM(log)", "랜덤 포레스트", "그래디언트 부스팅", "SVR", "kNN", "단일 MLP", "MLP 앙상블 5", "GP(log)"]


# ---------------------------------------------------------------- (1) 100행
T100 = {"바퀴 최대하중": "바퀴최대_kgf", "최대 변위": "변위최대_mm", "옆 보 응력": "응력_옆보_MPa", "앞 받침 응력(h5 상대)": "응력_앞받침_MPa"}


def part100():
    d = pd.read_csv(NX / "dataset_all.csv", encoding="utf-8-sig")
    X = d[["tb_mm", "tf_mm", "a_y_g"]].to_numpy(float)
    Y = d[list(T100.values())].to_numpy(float)
    near = np.abs(X[:, 2] - KNOT) <= 0.012
    tn = list(T100)
    oof = {k: np.zeros_like(Y) for k in ORDER100}
    seed_oof = {s: np.zeros_like(Y) for s in SEEDS_MLP}
    mem_oof = [np.zeros_like(Y) for _ in SEEDS_MLP]
    for i, (tr, te) in enumerate(OUTER.split(X)):
        P, ex, _ = run_split("100", X[tr], Y[tr], X[te])
        for k in ORDER100:
            oof[k][te] = P[k]
        for s in SEEDS_MLP:
            seed_oof[s][te] = ex["단일 MLP 시드"][s]
        for s, Pm in enumerate(ex["앙상블 구성망"]):
            mem_oof[s][te] = Pm
        print(f"  [100행] fold {i + 1}/5", flush=True)
    cv = {t: {k: {"R2": r2_score(Y[:, j], oof[k][:, j]), "MAE": mae(Y[:, j], oof[k][:, j]),
                  "MAE_전환근처": mae(Y[near, j], oof[k][near, j])} for k in ORDER100} for j, t in enumerate(tn)}

    def spread(dct):
        return {t: {"R2_최소": min(r2_score(Y[:, j], p[:, j]) for p in dct), "R2_최대": max(r2_score(Y[:, j], p[:, j]) for p in dct),
                    "MAE_최소": min(mae(Y[:, j], p[:, j]) for p in dct), "MAE_최대": max(mae(Y[:, j], p[:, j]) for p in dct)}
                for j, t in enumerate(tn)}
    ext_def = {"a_y 상위 20 %": X[:, 2] > np.quantile(X[:, 2], 0.8), "tb 하위 20 %": X[:, 0] < np.quantile(X[:, 0], 0.2)}
    ext = {}
    for en, te in ext_def.items():
        P, _, _ = run_split("100", X[~te], Y[~te], X[te])
        ext[en] = {"뺀_점수": int(te.sum()), "범위": [float(X[te][:, 2 if "a_y" in en else 0].min()), float(X[te][:, 2 if "a_y" in en else 0].max())],
                   "MAE": {t: {k: mae(Y[te, j], P[k][:, j]) for k in ORDER100} for j, t in enumerate(tn)}}
        print(f"  [100행] 외삽 {en}", flush=True)
    _, _, info = run_split("100", X, Y, X[:5], timing=True)
    return {"점수": len(X), "전환근처_점수": int(near.sum()), "cv": cv, "외삽": ext,
            "단일MLP_시드0~4_범위": spread([seed_oof[s] for s in SEEDS_MLP]),
            "MLP앙상블_구성망1개_시드0~4_범위": spread(mem_oof), "시간_및_설정(전체100행)": info}


# ---------------------------------------------------------------- (2) 판 응력 50형상 + 78 판정
def holdout():
    """review_extra.accuracy 와 같은 홀드아웃 구성."""
    hold = []
    for f in PM.HOLD_JSON:
        for k, r in json.loads((NX / f).read_text(encoding="utf-8")).items():
            if f == "pilot_gate5.json" and k == "base":
                continue
            hold.append((f"{f.split('.')[0]}:{k}", [r["t"], r["bs"], r["rib"]], r))
    X = np.array([h[1] for h in hold], float)
    Y = np.array([[PM.val(h[2], tg) for tg in O.TG] for h in hold])
    return hold, X, Y


IC = [i for i, tg in enumerate(O.TG) if tg.startswith("C_")]


def judge(Y, Yp, m):
    def gov(Ym, k):
        Z = Ym.copy(); Z[:, IC] *= k / 1.78
        return Z.max(axis=1)
    right = tot = unsafe = safe_side = 0
    ok = np.ones(int(m.sum()), bool)
    for k, sf in PM.SCEN:
        a = 245.0 / sf
        tr, pr = gov(Y[m], k) <= a, gov(Yp[m], k) <= a
        right += int(np.sum(tr == pr)); tot += len(tr)
        unsafe += int(np.sum(pr & ~tr)); safe_side += int(np.sum(~pr & tr))
        ok &= (tr == pr)
    g_t, g_p = Y[m].max(axis=1), Yp[m].max(axis=1)
    return {"정답률_%": round(right / tot * 100, 1), "판정수": tot, "위험오판(불합격→합격)": unsafe, "보수오판(합격→불합격)": safe_side,
            "6판정모두맞힌형상": f"{int(ok.sum())}/{int(m.sum())}",
            "9응력_MAPE_%": round(float(np.mean(np.abs(Yp[m] - Y[m]) / Y[m] * 100)), 2),
            "지배응력_MAPE_%": round(float(np.mean(np.abs(g_p - g_t) / g_t * 100)), 2)}


def part50():
    df = pd.concat([pd.read_csv(NX / f, encoding="utf-8-sig") for f in PM.TRAIN], ignore_index=True)
    X = df[S1.X_COLS].to_numpy(float)
    Y = df[O.TG].to_numpy(float)

    def summ(Yt, P):
        return {"R2_평균": float(np.mean([r2_score(Yt[:, j], P[:, j]) for j in range(Yt.shape[1])])) if len(Yt) > 2 else None,
                "R2_최소": float(np.min([r2_score(Yt[:, j], P[:, j]) for j in range(Yt.shape[1])])) if len(Yt) > 2 else None,
                "MAE_평균_MPa": float(np.mean(np.abs(P - Yt))), "MAPE_평균_%": float(np.mean(np.abs(P - Yt) / Yt * 100)),
                "MAPE_최대_%": float(np.max(np.abs(P - Yt) / Yt * 100))}
    oof = {k: np.zeros_like(Y) for k in ORDER50}
    seed_oof = {s: np.zeros_like(Y) for s in SEEDS_MLP}
    for i, (tr, te) in enumerate(OUTER.split(X)):
        P, ex, _ = run_split("50", X[tr], Y[tr], X[te])
        for k in ORDER50:
            oof[k][te] = P[k]
        for s in SEEDS_MLP:
            seed_oof[s][te] = ex["단일 MLP 시드"][s]
        print(f"  [판 응력] fold {i + 1}/5", flush=True)
    cv = {k: summ(Y, oof[k]) for k in ORDER50}
    cv_seed = {s: summ(Y, seed_oof[s]) for s in SEEDS_MLP}
    ext_def = {"t 하위 20 %": X[:, 0] <= np.quantile(X[:, 0], 0.2), "t 상위 20 %": X[:, 0] >= np.quantile(X[:, 0], 0.8)}
    ext = {}
    for en, te in ext_def.items():
        P, _, _ = run_split("50", X[~te], Y[~te], X[te])
        ext[en] = {"뺀_점수": int(te.sum()), "t_범위": [float(X[te, 0].min()), float(X[te, 0].max())],
                   "모델별": {k: summ(Y[te], P[k]) for k in ORDER50}}
        print(f"  [판 응력] 외삽 {en}", flush=True)
    # 78 판정: 50형상 전체로 학습
    hold, Xh, Yh = holdout()
    P, ex, info = run_split("50", X, Y, Xh, timing=True)
    base = json.loads((NX / "pilot_gate5.json").read_text(encoding="utf-8"))["base"]
    P = {"손계산(1/t²)": np.array([[PM.val(base, tg) * (12.0 / x[0]) ** 2 for tg in O.TG] for x in Xh]), **P}
    subsets = {"전체13": np.ones(len(hold), bool), "e1~e4제외9": np.array([not h[0].startswith("pilot_gate5") for h in hold])}
    acc = {k: {sn: judge(Yh, Pk, m) for sn, m in subsets.items()} for k, Pk in P.items()}
    acc_seed = {s: judge(Yh, ex["단일 MLP 시드"][s], subsets["전체13"]) for s in SEEDS_MLP}
    # 기존 값 재현 점검 (review_extra.json 전체13)
    want = {"손계산(1/t²)": (61.5, 0), "선형": (89.7, 5), "2차 RSM(log)": (88.5, 2), "GP(log)": (94.9, 0)}
    rep = {k: {"기존": list(v), "이번": [acc[k]["전체13"]["정답률_%"], acc[k]["전체13"]["위험오판(불합격→합격)"]]} for k, v in want.items()}
    for k, r in rep.items():
        r["일치"] = tuple(r["기존"]) == tuple(r["이번"])
    if not QUICK:
        bad = [k for k, r in rep.items() if not r["일치"]]
        assert not bad, f"기존 78 판정 재현 실패: {rep}"
    in_range = [h[0] for h, x in zip(hold, Xh) if x[0] < X[:, 0].min() or x[0] > X[:, 0].max()]
    return {"학습점": len(X), "cv(5-fold)": cv, "단일MLP_시드0~4": cv_seed, "외삽": ext,
            "78판정": {"홀드아웃": [h[0] for h in hold], "학습_t범위_밖_홀드아웃": in_range, "방법별": acc,
                     "단일MLP_시드0~4(전체13)": acc_seed, "기존값_재현": rep},
            "시간_및_설정(전체50형상)": info}


def main():
    t_all = time.time()
    cfg = {"실행일": time.strftime("%Y-%m-%d %H:%M"), "장치": "CPU (CUDA_VISIBLE_DEVICES 비움, torch.cuda.is_available()=" + str(torch.cuda.is_available()) + ")",
           "CPU": platform.processor(), "논리코어": os.cpu_count(), "torch_스레드": TORCH_THREADS, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
           "그리드탐색_n_jobs": -1, "랜덤포레스트_n_jobs": 1, "python": platform.python_version(), "sklearn": sklearn.__version__, "torch": torch.__version__,
           "xgboost": "미설치 → sklearn HistGradientBoostingRegressor", "바깥분할": "KFold(5, shuffle, 시드 0)", "안쪽분할": "KFold(5, shuffle, 시드 1), 점수 원 단위 MAE",
           "그리드": {k: {g: [list(x) if isinstance(x, tuple) else x for x in v] for g, v in grid.items()} for k, (_, grid) in NEW.items()},
           "MLP앙상블_epoch": {"100행": EP100, "판응력": EP50}, "축소판": QUICK}
    print("(1) 100행", flush=True)
    r100 = part100()
    print("(2) 판 응력 50형상 + 78 판정", flush=True)
    r50 = part50()
    out = {"설정": cfg, "100행": r100, "판응력50": r50, "총_실행_초": round(time.time() - t_all, 1)}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    # 화면 요약
    for t, v in r100["cv"].items():
        print(f"\n[100행 {t}] R2 / MAE / 전환근처 MAE / 외삽 MAE(a_y 상위, tb 하위)")
        for k in ORDER100:
            e1, e2 = r100["외삽"]["a_y 상위 20 %"]["MAE"][t][k], r100["외삽"]["tb 하위 20 %"]["MAE"][t][k]
            print(f"  {k:10s} {v[k]['R2']:.4f}  {v[k]['MAE']:.3f}  {v[k]['MAE_전환근처']:.3f}  {e1:.3f}  {e2:.3f}")
    print("\n[판 응력 50형상] R2평균 / MAPE평균 / 외삽 MAPE(t 하위, t 상위) / 78 판정 정답률, 위험오판")
    for k in ["손계산(1/t²)"] + ORDER50:
        a = r50["78판정"]["방법별"][k]["전체13"]
        if k in r50["cv(5-fold)"]:
            c = r50["cv(5-fold)"][k]; e = r50["외삽"]
            print(f"  {k:12s} {c['R2_평균']:.4f}  {c['MAPE_평균_%']:.2f}  {e['t 하위 20 %']['모델별'][k]['MAPE_평균_%']:.2f}  "
                  f"{e['t 상위 20 %']['모델별'][k]['MAPE_평균_%']:.2f}  {a['정답률_%']}  {a['위험오판(불합격→합격)']}")
        else:
            print(f"  {k:12s} -  -  -  -  {a['정답률_%']}  {a['위험오판(불합격→합격)']}")
    print(f"\n재현 점검 {r50['78판정']['기존값_재현']}")
    print(f"총 {out['총_실행_초']} 초 → {OUT}")


def fig():
    """결과 JSON → 분석/그림/fig_모델비교_근거.png (판 응력: 5-fold 와 외삽 오차, 78 판정 정답률과 위험 오판)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "savefig.dpi": 160})
    r = json.loads(OUT.read_text(encoding="utf-8"))["판응력50"]
    names = ["손계산(1/t²)"] + ORDER50
    lab = {"손계산(1/t²)": "손계산 1/t²", "2차 RSM(log)": "2차 RSM", "GP(log)": "GP", "그래디언트 부스팅": "그래디언트 부스팅(HGB)"}
    pick = {"GP(log)", "MLP 앙상블 5"}
    ink, ink2, grid_c = "#191919", "#666666", "#e6e6e6"
    c1, c2, gray = "#257de0", "#f47230", "#b4b4b4"
    y = np.arange(len(names))[::-1]
    fig_, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5.6), gridspec_kw={"width_ratios": [1.25, 1]}, sharey=True)
    h = 0.36
    for i, k in enumerate(names):
        if k not in r["cv(5-fold)"]:
            a1.text(1.05, y[i], "예측 오차 비교 대상 아님(판정만)", va="center", fontsize=8.5, color=ink2)
            continue
        v1 = r["cv(5-fold)"][k]["MAPE_평균_%"]; v2 = r["외삽"]["t 하위 20 %"]["모델별"][k]["MAPE_평균_%"]
        a1.barh(y[i] + h / 2, v1, h * 0.92, color=c1); a1.barh(y[i] - h / 2, v2, h * 0.92, color=c2)
        a1.text(v1 * 1.06, y[i] + h / 2, f"{v1:.1f}", va="center", fontsize=8, color=ink)
        a1.text(v2 * 1.06, y[i] - h / 2, f"{v2:.1f}", va="center", fontsize=8, color=ink)
    a1.set_xscale("log"); a1.set_xlim(1, 100)
    a1.set_xticks([1, 2, 5, 10, 20, 50, 100]); a1.set_xticklabels(["1", "2", "5", "10", "20", "50", "100"]); a1.minorticks_off()
    a1.set_xlabel("9응력 평균 절대 백분율 오차 MAPE (%, 로그 눈금)", color=ink2)
    a1.set_yticks(y); a1.set_yticklabels([lab.get(k, k) for k in names])
    for t in a1.get_yticklabels():
        if t.get_text() in ("GP", "MLP 앙상블 5"):
            t.set_fontweight("bold")
    from matplotlib.patches import Patch
    a1.legend(handles=[Patch(color=c1, label="5-fold 교차검증 (50형상)"), Patch(color=c2, label="외삽: t 하위 20 % 빼고 학습 → 그 점 예측")],
              frameon=False, fontsize=8.5, loc="upper right")
    a1.set_title("판 응력 예측 오차 (낮을수록 좋음)", loc="left", fontweight="bold", color=ink)
    for i, k in enumerate(names):
        a = r["78판정"]["방법별"][k]["전체13"]
        a2.barh(y[i], a["정답률_%"], 0.6, color=c1 if k in pick else gray)
        u = a["위험오판(불합격→합격)"]
        txt = f"{a['정답률_%']:.1f} %  위험 오판 {u}"
        if k == "단일 MLP":
            sd = r["78판정"]["단일MLP_시드0~4(전체13)"].values()
            acc_ = [v["정답률_%"] for v in sd]; un_ = [v["위험오판(불합격→합격)"] for v in sd]
            txt = f"{a['정답률_%']:.1f} % (시드 0)  위험 오판 {u}\n시드 0~4: {min(acc_):.1f}~{max(acc_):.1f} %, 위험 오판 {min(un_)}~{max(un_)}"
        a2.text(a["정답률_%"] + 0.6, y[i], txt, va="center", fontsize=8.5, linespacing=1.15,
                color=ink, fontweight="bold" if k in pick else "normal")
    a2.set_xlim(50, 118); a2.set_xticks([50, 60, 70, 80, 90, 100])
    a2.set_xlabel("합격, 불합격 판정 정답률 (%), 학습에 안 쓴 NFX 13형상 × 시나리오 6 = 78 판정", color=ink2)
    a2.set_title("78 판정 정답률과 위험 오판 수 (불합격을 합격으로)", loc="left", fontweight="bold", color=ink)
    for ax in (a1, a2):
        ax.grid(axis="x", color=grid_c, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=ink2)
    fig_.suptitle("모델 비교군 확장: 판 응력 대리모델 (CPU 실행, 같은 분할, 새 모델은 안쪽 교차검증으로 튜닝)", x=0.01, ha="left", fontweight="bold", color=ink)
    fig_.tight_layout()
    p = HERE / "분석" / "그림" / "fig_모델비교_근거.png"
    fig_.savefig(p, facecolor="white"); print("그림", p)


if __name__ == "__main__":
    if "--fig" in sys.argv:
        fig()
    else:
        main()

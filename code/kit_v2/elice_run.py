"""앨리스(엘리스 클라우드) GPU 실행 묶음 v2 — 가명화·정규화된 데이터로 [0]~[7] 을 차례로 돌린다.

쓰는 법(보통은 run_secure.py 가 복호화한 뒤 부른다): python -X utf8 elice_run.py <결과폴더> [--quick] [--rep N] [--only 1,2,4] [--no-cpu4]
  --quick : 환경 점검용(작게) — [3] 건너뜀, [4] 반복 20·MLP 300 epoch, [6]·[7] 작게
  --no-cpu4 : [8]([4] 전체 CPU 실측)을 건너뜀(시간이 빠듯할 때)
하는 일:
  [0] 환경 기록: 시각, 호스트, OS, CPU 모델·코어, Python·torch·CUDA 버전, GPU 이름·메모리, nvidia-smi, 묶음 파일 SHA-256
  [1] 1차 데이터셋(100행 + 검증 8건) MLP 5시드 앙상블 vs GP — gpu_train.py
  [2] 판 응력 50형상 GPU 가우스 과정(TorchGP) 5-fold
  [3] 50형상 모델 비교: MLP 3구조 × 시드 5 (단일·앙상블) vs GP, 5-fold × 분할 3회
  [4] 데이터 양 결정 실험: 학습 수 10~50 × 반복 200, GP·MLP 배치 학습(확인용 모델 약 2.2만 개) — precision_gpu.py
  [5] 재학습 → 모델 버전 기록(model_version.json) — extra_v2.py
  [6] 불확실성 보정: GP σ 대 MLP deep ensemble — extra_v2.py
  [7] CPU 대 GPU 시간: 같은 작업을 장치만 바꿔 측정(대표 부분) — timing.py
  [8] [4] 전체를 CPU 로 다시 실행해 시간 실측(같은 코드·시드, 장치만 cpu) — 결과는 <결과폴더>/cpu4/
장치 선택: [2] 는 GPU 와 CPU 로 모두 돌려 시간을 기록하고, 본 결과는 실측이 빠른 장치의 것을 쓴다(gp50_device.json).
GPU 결과(gp50_preds.npz)도 그대로 남겨 로컬 RTX 3060 재현 비교에 쓴다.
데이터는 반출 전에 열 최소화·정규화·가명화(x1.., y1..)되어 있다. 원래 단위 지표는 내부(내 PC)의 restore_score.py 가 계산한다.
여기서 찍는 R²·MAE 는 정규화 공간 값이다.
"""
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
sys.path.insert(0, str(HERE))


class Tee:
    def __init__(self, *s):
        self.s = s

    def write(self, x):
        for f in self.s:
            f.write(x); f.flush()
        return len(x)

    def flush(self):
        for f in self.s:
            f.flush()

    def reconfigure(self, **kw):
        pass


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def check_imports():
    miss = []
    for m in ("numpy", "pandas", "sklearn", "torch"):
        try:
            __import__(m)
        except ImportError:
            miss.append(m)
    if miss:
        print("없는 패키지: " + ", ".join(miss))
        print("설치: pip install " + " ".join({"sklearn": "scikit-learn"}.get(m, m) for m in miss))
        sys.exit(1)


def env_info(out):
    import numpy, pandas, sklearn, torch
    from timing import cpu_model
    e = {"시각": datetime.now().isoformat(timespec="seconds"), "호스트": socket.gethostname(),
         "OS": platform.platform(), "python": sys.version.split()[0], "numpy": numpy.__version__,
         "pandas": pandas.__version__, "sklearn": sklearn.__version__, "torch": torch.__version__,
         "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
         "cuda_사용가능": torch.cuda.is_available(), "cpu_모델": cpu_model(), "cpu_논리코어": os.cpu_count(),
         "torch_스레드": torch.get_num_threads(), "묶음": "v2(가명화·정규화)"}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        e.update({"gpu": p.name, "gpu_메모리_GiB": round(p.total_memory / 2**30, 1), "gpu_개수": torch.cuda.device_count()})
    try:
        smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30).stdout
    except Exception as ex:
        smi = f"nvidia-smi 실행 실패: {ex}"
    (out / "nvidia-smi.txt").write_text(smi, encoding="utf-8")
    e["파일_sha256_앞16"] = {p.name: sha(p) for p in sorted(list(HERE.glob("*.py")) + list(DATA.glob("*.csv")) + [HERE / "config.json"])}
    return e


def load50():
    import pandas as pd
    return pd.read_csv(DATA / "t2.csv", encoding="utf-8-sig")


T50 = [f"y{i}" for i in range(1, 12)]   # 9 응력 + 변위 2
X50 = ["x1", "x2", "x3"]


def gp50(out, tag=""):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.model_selection import KFold, cross_val_predict
    from gp_torch import TorchGP, DEV

    df = load50()
    X = df[X50].to_numpy(float)
    rows, P = [], np.zeros((len(df), len(T50)))
    print(f"\n[2] 판 응력 {len(df)}형상 GPU 가우스 과정 (TorchGP, 장치 {DEV}) 5-fold 1회 시드 0 — 정규화 공간")
    print(f"{'목표':<8}{'R2':>9}{'MAE':>9}{'초':>8}")
    t_all = time.time()
    for j, tg in enumerate(T50):
        y = df[tg].to_numpy(float)
        t0 = time.time()
        P[:, j] = cross_val_predict(TorchGP(), X, y, cv=KFold(5, shuffle=True, random_state=0))
        r = {"목표": tg, "CV_R2": round(float(r2_score(y, P[:, j])), 4), "CV_MAE": round(float(mean_absolute_error(y, P[:, j])), 4),
             "초": round(time.time() - t0, 1)}
        rows.append(r)
        print(f"{tg:<8}{r['CV_R2']:>9.4f}{r['CV_MAE']:>9.4f}{r['초']:>8.1f}")
    print(f"  합계 {time.time() - t_all:.0f}초")
    tot = round(time.time() - t_all, 1)
    np.savez_compressed(out / f"gp50_preds{tag}.npz", P=P)
    pd.DataFrame(rows).to_csv(out / f"gp50_cv_norm{tag}.csv", index=False, encoding="utf-8-sig")
    (out / f"gp50_time{tag}.json").write_text(json.dumps({"장치": str(DEV), "합계_초": tot}, ensure_ascii=False), encoding="utf-8")
    return {r["목표"]: r["CV_R2"] for r in rows}


def on_cpu(out, what, extra=()):
    """같은 코드를 LPM_DEVICE=cpu 자식 프로세스로 돌린다(장치만 바꿈)."""
    env = dict(os.environ, LPM_DEVICE="cpu", PYTHONIOENCODING="utf-8")
    cmd = [sys.executable, "-u", "-X", "utf8", str(Path(__file__).resolve()), "--cpu-child", what, str(out)] + list(extra)
    p = subprocess.Popen(cmd, cwd=str(HERE), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    for ln in p.stdout:
        print("  │cpu " + ln.rstrip(), flush=True)
    return p.wait()


def gp50_both(out):
    """[2] 를 기본 장치(GPU)와 CPU 로 모두 돌리고 빠른 쪽을 본 결과 장치로 기록한다."""
    import torch
    cv = gp50(out)
    dev = {"기본": json.loads((out / "gp50_time.json").read_text(encoding="utf-8"))}
    if torch.cuda.is_available():
        print("\n[2] 같은 작업을 CPU 로(장치만 바꿈)")
        rc = on_cpu(out, "gp50")
        if rc == 0 and (out / "gp50_time_cpu.json").exists():
            dev["cpu"] = json.loads((out / "gp50_time_cpu.json").read_text(encoding="utf-8"))
    g, c = dev["기본"]["합계_초"], dev.get("cpu", {}).get("합계_초")
    pick = "cpu" if c is not None and c < g else dev["기본"]["장치"]
    info = {"GPU_초" if dev["기본"]["장치"].startswith("cuda") else "기본_초": g, "CPU_초": c,
            "CPU÷GPU": round(c / g, 2) if c else None, "본결과_장치": pick,
            "본결과_파일": "gp50_preds_cpu.npz" if pick == "cpu" else "gp50_preds.npz",
            "설명": "같은 코드·시드·5-fold, 장치만 바꿈. 본 결과는 실측이 빠른 장치. GPU 결과 gp50_preds.npz 는 재현 비교용으로 남김"}
    (out / "gp50_device.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  [2] 장치별 시간: GPU {g}초, CPU {c}초 → 본 결과 장치 {pick}")
    return cv


SWEEP_CFG = [(64, 2), (64, 3), (128, 3)]
SWEEP_SEEDS = [0, 1, 2, 3, 4]
SWEEP_REPEATS = [0, 1, 2]
SWEEP_EPOCHS = 3000


def mlp_multi(Xtr, Ytr, width, depth, seed, dev):
    """v1 mlp_multi 와 같은 망(입력·출력 표준화). log 변환은 반출 전에 끝나 있다."""
    import numpy as np
    import torch
    xm, xs = Xtr.mean(0), Xtr.std(0) + 1e-9
    ym, ys = Ytr.mean(0), Ytr.std(0) + 1e-9
    X = torch.tensor((Xtr - xm) / xs, dtype=torch.float32, device=dev)
    Y = torch.tensor((Ytr - ym) / ys, dtype=torch.float32, device=dev)
    torch.manual_seed(seed)
    layers, d = [], X.shape[1]
    for _ in range(depth):
        layers += [torch.nn.Linear(d, width), torch.nn.SiLU()]; d = width
    net = torch.nn.Sequential(*layers, torch.nn.Linear(d, Y.shape[1])).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, SWEEP_EPOCHS, eta_min=1e-5)
    for _ in range(SWEEP_EPOCHS):
        opt.zero_grad()
        torch.nn.functional.mse_loss(net(X), Y).backward(); opt.step(); sch.step()

    def predict(Xn):
        with torch.no_grad():
            z = torch.tensor((Xn - xm) / xs, dtype=torch.float32, device=dev)
            return net(z).cpu().numpy() * ys + ym
    return predict


def sweep50(out):
    import numpy as np
    from sklearn.model_selection import KFold
    from gp_torch import TorchGP, pick_device

    dev = pick_device()
    df = load50()
    X, Y = df[X50].to_numpy(float), df[T50].to_numpy(float)
    print(f"\n[3] 50형상 모델 비교: MLP {len(SWEEP_CFG)}구조 × 시드 {len(SWEEP_SEEDS)} vs GP, 5-fold × 분할 {len(SWEEP_REPEATS)}회 (장치 {dev})")
    npz, t_all = {}, time.time()
    for rep in SWEEP_REPEATS:
        folds = list(KFold(5, shuffle=True, random_state=rep).split(X))
        t0 = time.time(); P = np.zeros_like(Y)
        for a, b in folds:
            for i in range(len(T50)):
                P[b, i] = TorchGP().fit(X[a], Y[a, i]).predict(X[b])
        npz[f"GP_rep{rep}"] = P
        print(f"  분할 {rep} GP {time.time() - t0:.0f}초")
        for w, d in SWEEP_CFG:
            t0 = time.time(); Ps = np.zeros((len(SWEEP_SEEDS),) + Y.shape)
            for a, b in folds:
                for k, s in enumerate(SWEEP_SEEDS):
                    Ps[k, b] = mlp_multi(X[a], Y[a], w, d, s, dev)(X[b])
            npz[f"MLP_{w}x{d}_rep{rep}"] = Ps
            print(f"  분할 {rep} MLP {w}x{d} {time.time() - t0:.0f}초")
    np.savez_compressed(out / "sweep50_preds.npz", **npz)
    print(f"  [3] 합계 {time.time() - t_all:.0f}초")


def timing(out, quick):
    import torch
    devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    res = {}
    for d in devs:
        f = out / f"timing_{d}.json"
        env = dict(os.environ, LPM_DEVICE=d, PYTHONIOENCODING="utf-8")
        cmd = [sys.executable, "-u", "-X", "utf8", str(HERE / "timing.py"), str(f)] + (["--quick"] if quick else [])
        p = subprocess.Popen(cmd, cwd=str(HERE), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
        for ln in p.stdout:
            print("  " + ln.rstrip())
        p.wait()
        res[d] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"오류": f"종료 코드 {p.returncode}"}
    if "cpu" in res and "cuda" in res and "작업" in res["cpu"] and "작업" in res["cuda"]:
        print("  작업  CPU 초  GPU 초  CPU/GPU")
        for a, b in zip(res["cpu"]["작업"], res["cuda"]["작업"]):
            print(f"  {a['키']}  {a['초']:>7.1f} {b['초']:>7.1f}  {a['초'] / max(b['초'], 1e-9):>6.2f}")


def cpu_child(av):
    what, out = av[0], Path(av[1])
    if what == "gp50":
        gp50(out, "_cpu")
    elif what == "prec":
        import precision_gpu
        o = out / "cpu4"; o.mkdir(exist_ok=True)
        rep = int(av[av.index("--rep") + 1]) if "--rep" in av else 200
        precision_gpu.run(o, rep=rep, quick="--quick" in av)


def main():
    if sys.argv[1:2] == ["--cpu-child"]:
        return cpu_child(sys.argv[2:])
    check_imports()
    import torch
    av = sys.argv[1:]
    quick = "--quick" in av
    rep = int(av[av.index("--rep") + 1]) if "--rep" in av else (20 if quick else 200)
    only = set(av[av.index("--only") + 1].split(",")) if "--only" in av else None
    skip = {av[av.index(k) + 1] for k in ("--rep", "--only") if k in av}
    args = [a for a in av if not a.startswith("--") and a not in skip]
    gname = torch.cuda.get_device_name(0).replace(" ", "_") if torch.cuda.is_available() else "CPU"
    out = Path(args[0]) if args else HERE / f"results_{gname}_{datetime.now():%Y%m%d_%H%M}"
    if not out.is_absolute():
        out = HERE / out
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "run.log", "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log)
    want = lambda k: only is None or k in only

    e = env_info(out)
    print(("GPU 실행: " + e["gpu"]) if e["cuda_사용가능"] else "주의: GPU 없음 — CPU 실행 (GPU 증빙으로 쓰지 말 것)")
    print(json.dumps(e, ensure_ascii=False, indent=1))
    (out / "env.json").write_text(json.dumps(e, ensure_ascii=False, indent=1), encoding="utf-8")
    steps, t0 = {}, time.time()

    def step(k, fn):
        s = time.time(); r = fn(); steps[k] = round(time.time() - s, 1); return r

    if want("1"):
        import gpu_train
        print("\n[1] 1차 데이터셋 MLP 5시드 앙상블 vs GP")
        step("1", lambda: gpu_train.main(str(DATA / "t1.csv"), str(DATA / "v1.csv"), str(out)))
    cv = step("2", lambda: gp50_both(out)) if want("2") else None
    if want("3") and not quick:
        step("3", lambda: sweep50(out))
    if want("4"):
        import precision_gpu
        step("4", lambda: precision_gpu.run(out, rep=rep, quick=quick))
    import extra_v2
    if want("5"):
        step("5", lambda: extra_v2.model_version(out, e, cv_norm=cv, quick=quick))
    if want("6"):
        step("6", lambda: extra_v2.calib(out, quick=quick))
    if want("7"):
        step("7", lambda: timing(out, quick))
    if want("8") and "--no-cpu4" not in av and torch.cuda.is_available():
        print(f"\n[8] [4] 전체를 CPU 로 다시 실행(시간 실측, 반복 {rep}) — 결과 cpu4/")
        step("8", lambda: on_cpu(out, "prec", ["--rep", str(rep)] + (["--quick"] if quick else [])))
    (out / "steps.json").write_text(json.dumps({"단계별_초": steps, "전체_초": round(time.time() - t0, 1), "quick": quick, "rep": rep},
                                               ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n단계별 초: {steps}")
    print(f"전체 {time.time() - t0:.0f}초. 결과 폴더: {out}")
    sys.stdout = sys.__stdout__
    log.close()


if __name__ == "__main__":
    main()

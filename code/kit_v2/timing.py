"""[7] CPU 대 GPU 시간 — 같은 코드·같은 시드·같은 작업을 장치만 바꿔 잰다.

쓰는 법: LPM_DEVICE=cpu python -X utf8 timing.py <결과.json> [--quick]
        LPM_DEVICE=cuda python -X utf8 timing.py <결과.json> [--quick]
(elice_run.py [7] 이 두 번 따로 띄운다. 장치는 프로세스를 시작할 때 정해지므로 한 프로세스에서 섞지 않는다.)

재는 작업(대표 부분 — 전체 단계를 CPU 로 다 돌리지 않는다. 결과에 '대표 부분'으로 표시):
  T1 [1] MLP 5시드 앙상블 학습 (1차 데이터 학습분 80행, 64×3, 6000 epoch)   — gpu_train.ensemble
  T2 [2] GP 5-fold 1목표 (50형상, TorchGP float64)                         — gp_torch.TorchGP
  T3 [4] 일부: 학습 수 30 × 반복 20 — 배치 GP(180개) + 배치 MLP(100개, 3000 epoch) — precision_gpu.gp_batch / mlp_batch
각 작업 앞에 아주 짧은 예열(장치 초기화)을 하고 시간에서 뺀다. GPU 는 torch.cuda.synchronize() 뒤 잰다.
"""
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def cpu_model():
    try:
        if os.path.exists("/proc/cpuinfo"):
            for ln in open("/proc/cpuinfo", encoding="utf-8", errors="replace"):
                if ln.lower().startswith("model name"):
                    return ln.split(":", 1)[1].strip()
        if os.name == "nt":
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except Exception:
        pass
    return platform.processor() or "?"


def hw():
    h = {"cpu_모델": cpu_model(), "cpu_논리코어": os.cpu_count(), "torch_스레드": torch.get_num_threads(), "OS": platform.platform(),
         "torch": torch.__version__}
    try:
        h["cpu_할당코어(affinity)"] = len(os.sched_getaffinity(0))
    except Exception:
        pass
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        h.update({"gpu": p.name, "gpu_메모리_GiB": round(p.total_memory / 2**30, 1)})
    return h


def main(path, quick=False):
    from gp_torch import TorchGP, pick_device
    import gpu_train
    import precision_gpu as PG
    from sklearn.model_selection import KFold, train_test_split

    dev = pick_device()
    sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)
    t1 = pd.read_csv(HERE / "data" / "t1.csv", encoding="utf-8-sig")
    t2, h2 = PG.load()
    X1, Y1 = t1[gpu_train.FEATURES].values, t1[gpu_train.TARGETS].values
    ia, _ = train_test_split(np.arange(len(X1)), test_size=0.2, random_state=42)
    X2 = t2[PG.XC].to_numpy(float); y2 = t2["y1"].to_numpy(float)
    ep1 = 600 if quick else 6000
    n3, R3, ep3 = 30, (5 if quick else 20), (300 if quick else 3000)
    rec = {"장치": str(dev), "하드웨어": hw(), "quick": quick, "작업": []}
    print(f"[7] 시간 측정 — 장치 {dev} | {rec['하드웨어'].get('gpu') if dev.type == 'cuda' else rec['하드웨어']['cpu_모델']} | torch 스레드 {torch.get_num_threads()}")

    def timed(key, desc, fn, warm):
        warm(); sync()
        t0 = time.perf_counter(); fn(); sync(); sec = time.perf_counter() - t0
        rec["작업"].append({"키": key, "작업": desc, "초": round(sec, 2)})
        print(f"  {key} {desc}: {sec:.1f}초", flush=True)

    timed("T1", f"[1] MLP 5시드 앙상블 학습(80행, 64×3, {ep1} epoch)",
          lambda: gpu_train.ensemble(X1[ia], Y1[ia], epochs=ep1)(X1[:5]),
          lambda: gpu_train.fit_mlp(X1[ia], Y1[ia], 0, epochs=5))
    timed("T2", "[2] GP 5-fold 1목표(50형상, float64)",
          lambda: [TorchGP().fit(X2[a], y2[a]).predict(X2[b]) for a, b in KFold(5, shuffle=True, random_state=0).split(X2)],
          lambda: TorchGP(iters=3, starts=1).fit(X2[:10], y2[:10]))
    rng = np.random.default_rng(16)
    idx = torch.tensor(np.stack([np.sort(rng.choice(len(t2), n3, replace=False)) for _ in range(R3)]), device=dev)
    Xp = torch.tensor(X2, dtype=torch.float64, device=dev)
    Yp = torch.tensor(t2[PG.TG].to_numpy(float), dtype=torch.float64, device=dev)
    Xh = torch.tensor(h2[PG.XC].to_numpy(float), dtype=torch.float64, device=dev)
    timed("T3", f"[4] 일부: 학습 수 {n3} × 반복 {R3}, 배치 GP {R3 * 9}개 + 배치 MLP {R3 * 5}개({ep3} epoch)",
          lambda: (PG.gp_batch(Xp[idx], Yp[idx], Xh).cpu(), PG.mlp_batch(Xp[idx], Yp[idx], Xh, epochs=ep3).cpu()),
          lambda: (PG.gp_batch(Xp[idx[:1]], Yp[idx[:1]], Xh, iters=2), PG.mlp_batch(Xp[idx[:1]], Yp[idx[:1]], Xh, epochs=2)))
    Path(path).write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], quick="--quick" in sys.argv)

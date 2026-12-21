"""(내부 전용) 앨리스 실행 묶음 v2 만들기 — 열 최소화 · 정규화 · 가명화 · AES 암호화.

쓰는 법: python -X utf8 분석/앨리스_실행/make_kit_v2.py            (키: _내부_복원정보/kit_key.txt, 없으면 새로 만듦)
        LPM_KIT_KEY=... 로 키를 직접 줄 수도 있다.
입력(내부 원본): elice_gpu_run/data/*.csv (v1 묶음 데이터 = NFX 결과)
출력:
  kit_v2/data/t1.csv, v1.csv, t2.csv, h2.csv, kit_v2/config.json   (학습에 필요한 열만, x1.., y1.., 행 번호만)
  lpm_kit_v2.enc            kit_v2 전체(코드 + 데이터)를 AES-256-GCM 으로 암호화한 묶음 — 원격에 올리는 것
  앨리스_올릴파일_v2.zip     lpm_kit_v2.enc + run_secure.py (Jupyter 로 올릴 때 한 번에)
  _내부_복원정보/복원정보.json  열 대응표·스케일러·행 이름·구간 표시 — 묶음에 넣지 않음, 원래 단위 복원에만 씀
반출하지 않는 것: run_id(행 이름), 반력·시간·메시 h·단면·리브 응력(미수렴)·반력합·음수 표시·뜬바퀴 문자열, 경로·장비명·설계 파일(CAD·.nfx·.out).
정규화:
  1차 데이터(t1·v1): 입력 3개·출력 5개를 평균 0 · 표준편차 1 (기준 = t1)
  판 응력 50형상(t2·h2): 두께는 log 를 취한 뒤, 출력(응력 9 + 변위 2)도 log 를 취한 뒤 평균 0 · 표준편차 1 (기준 = t2).
  v1 모델이 안에서 하던 log 변환을 반출 전에 해 둔 것이라 원격 계산은 v1 과 같다(모델이 다시 표준화하므로 아핀 변환에 불변).
"""
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

A = Path(__file__).resolve().parent
SRC = A / "elice_gpu_run" / "data"
KIT = A / "kit_v2"
INT = A / "_내부_복원정보"
sys.path.insert(0, str(A))
import run_secure as RS  # noqa: E402

F1 = ["tb_mm", "tf_mm", "a_y_g"]
T1 = ["바퀴최대_kgf", "변위최대_mm", "응력_옆보_MPa", "응력_앞받침_MPa", "응력_뒤발판_MPa"]
F2 = ["t_mm", "bs_mm", "rib_mm"]
S9 = [f"{c}_{p}_1t_MPa" for c in "ACE" for p in ("앞받침", "뒤받침", "뒤발판")]
T2 = S9 + ["C_변위_mm", "E_변위_mm"]
LOGX = {"t_mm"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(f):
    return pd.read_csv(SRC / f, encoding="utf-8-sig")


def scaler(df, cols, logs):
    m = {}
    for c in cols:
        v = df[c].to_numpy(float)
        if c in logs:
            v = np.log(v)
        m[c] = {"변환": "log-z" if c in logs else "z", "평균": float(v.mean()), "표준편차": float(v.std())}
    return m


def apply(df, cols, sc, names):
    out = {}
    for c, nm in zip(cols, names):
        v = df[c].to_numpy(float)
        if sc[c]["변환"] == "log-z":
            v = np.log(v)
        out[nm] = (v - sc[c]["평균"]) / sc[c]["표준편차"]
    return pd.DataFrame(out)


def main():
    INT.mkdir(exist_ok=True)
    (KIT / "data").mkdir(parents=True, exist_ok=True)
    d1, dv = read("dataset_all.csv"), read("dataset_val.csv")
    d2 = pd.concat([read(f) for f in ("lhs30.csv", "al10.csv", "al2.csv")], ignore_index=True)
    ho = read("holdout13.csv")
    assert not set(d1.run_id) & set(dv.run_id)

    xn1, yn1 = [f"x{i}" for i in range(1, 4)], [f"y{i}" for i in range(1, 6)]
    xn2, yn2 = [f"x{i}" for i in range(1, 4)], [f"y{i}" for i in range(1, 12)]
    s1 = scaler(d1, F1 + T1, set())
    s2 = scaler(d2, F2 + T2, LOGX | set(T2))
    t1 = pd.concat([apply(d1, F1, s1, xn1), apply(d1, T1, s1, yn1)], axis=1)
    v1 = pd.concat([apply(dv, F1, s1, xn1), apply(dv, T1, s1, yn1)], axis=1)
    t2 = pd.concat([apply(d2, F2, s2, xn2), apply(d2, T2, s2, yn2)], axis=1)
    h2 = pd.concat([apply(ho, F2, s2, xn2), apply(ho, S9, s2, yn2[:9])], axis=1)
    files = {"t1.csv": t1, "v1.csv": v1, "t2.csv": t2, "h2.csv": h2}
    for f, df in files.items():
        df.to_csv(KIT / "data" / f, index=False, encoding="utf-8-sig", float_format="%.17g")
    cfg = {"묶음": "lpm_alice_v2", "데이터": {"t1.csv": {"입력": xn1, "출력": yn1}, "v1.csv": {"입력": xn1, "출력": yn1},
                                           "t2.csv": {"입력": xn2, "출력": yn2}, "h2.csv": {"입력": xn2, "출력": yn2[:9]}},
           "설명": "열 이름은 가명, 값은 정규화(평균 0·표준편차 1). 원래 이름·단위·스케일러는 묶음에 없다."}
    (KIT / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")

    # 내부 복원 정보 (묶음에 넣지 않음)
    info = {"주의": "내부 전용. 앨리스 묶음·결과 폴더에 넣지 않는다.",
            "t1": {"원본": "dataset_all.csv", "행": d1.run_id.tolist(), "열대응": {**dict(zip(xn1, F1)), **dict(zip(yn1, T1))},
                   "스케일러": s1, "뜬바퀴": (d1["뜬바퀴"] != "없음").astype(int).tolist()},
            "v1": {"원본": "dataset_val.csv", "행": dv.run_id.tolist(), "기준": "t1"},
            "t2": {"원본": ["lhs30.csv", "al10.csv", "al2.csv"], "행": d2.run_id.tolist(),
                   "열대응": {**dict(zip(xn2, F2)), **dict(zip(yn2, T2))}, "스케일러": s2},
            "h2": {"원본": "holdout13.csv", "행": ho.run_id.tolist(), "기준": "t2"},
            "원본_sha256": {p.name: sha(p) for p in sorted(SRC.glob("*.csv"))},
            "반출_sha256": {f: sha(KIT / "data" / f) for f in files}}
    (INT / "복원정보.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")

    # 반출본 자체 점검: 원래 열 이름·행 이름이 반출 파일에 없는지
    banned = set(F1 + T1 + F2 + T2) | set(d1.run_id) | set(ho.run_id) | set(d2.run_id) | {"run_id", "뜬바퀴", "MPa", "kgf", "_mm"}
    for f in list((KIT / "data").glob("*.csv")) + [KIT / "config.json"]:
        txt = f.read_text(encoding="utf-8-sig")
        hit = [b for b in banned if b in txt]
        assert not hit, f"{f.name} 에 원래 이름이 남음: {hit[:5]}"
    for f in KIT.glob("*.py"):
        txt = f.read_text(encoding="utf-8")
        hit = [b for b in ("C:\\", "C:/", "LPM_AI", "dataset_all", "holdout13", ".nfx", ".out\"") if b in txt]
        assert not hit, f"{f.name} 에 경로·원본 이름이 남음: {hit}"

    # 키
    kf = INT / "kit_key.txt"
    pw = os.environ.get("LPM_KIT_KEY")
    if not pw:
        if not kf.exists():
            kf.write_text(secrets.token_urlsafe(18) + "\n", encoding="utf-8")
            print(f"새 키를 만들었다: {kf} (이 파일은 내 PC 에만 둔다)")
        pw = kf.read_text(encoding="utf-8").strip()
    enc = A / "lpm_kit_v2.enc"
    enc.write_bytes(RS.encrypt(RS.zip_dir(KIT, "kit"), pw))
    assert RS.decrypt(enc.read_bytes(), pw)[:2] == b"PK"
    up = A / "앨리스_올릴파일_v2.zip"
    with zipfile.ZipFile(up, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(enc, enc.name); z.write(A / "run_secure.py", "run_secure.py")
    print(f"묶음: {enc.name} {enc.stat().st_size / 1024:.0f} KB SHA-256 {sha(enc)[:16]}…")
    print(f"올릴 파일 zip: {up.name} {up.stat().st_size / 1024:.0f} KB")
    print("반출 데이터:", {f: df.shape for f, df in files.items()})


if __name__ == "__main__":
    main()

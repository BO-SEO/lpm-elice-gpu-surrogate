"""앨리스 실행 결과와 로컬 RTX 3060 결과(같은 elice_run.py)를 나란히 비교한다.

쓰는 법: python -X utf8 분석/앨리스_실행/compare_elice.py <앨리스 결과폴더> [<로컬 결과폴더>]
  로컬 결과폴더 기본값: 분석/앨리스_실행/elice_gpu_run/results_local_RTX3060
출력: 화면 표 + <앨리스 결과폴더>/비교_로컬3060.md
"""
import json
import sys
from pathlib import Path

import pandas as pd

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent


def load(d):
    d = Path(d)
    e = json.loads((d / "env.json").read_text(encoding="utf-8"))
    g = json.loads((d / "gpu_results.json").read_text(encoding="utf-8"))
    gp = pd.read_csv(d / "gp50_cv.csv", encoding="utf-8-sig")
    sw = pd.read_csv(d / "sweep50_summary.csv", encoding="utf-8-sig") if (d / "sweep50_summary.csv").exists() else None
    return e, g, gp, sw


def main(argv=None, quiet=False):
    argv = sys.argv[1:] if argv is None else argv
    a = Path(argv[0])
    b = Path(argv[1]) if len(argv) > 1 else HERE / "elice_gpu_run" / "results_local_RTX3060"
    ea, ga, gpa, swa = load(a)
    eb, gb, gpb, swb = load(b)
    L = [f"# 앨리스 실행 vs 로컬 비교", "",
         f"- 앨리스: {ea.get('gpu', 'CPU')} | torch {ea['torch']} (CUDA {ea['torch_cuda']}) | {ea['시각']} | 호스트 {ea['호스트']}",
         f"- 로컬: {eb.get('gpu', 'CPU')} | torch {eb['torch']} (CUDA {eb['torch_cuda']}) | {eb['시각']}",
         f"- 코드·데이터 SHA-256 같음: {ea['파일_sha256_앞16'] == eb['파일_sha256_앞16']}", ""]
    for sec, title in (("split_80_20", "[1] 80/20"), ("cv5", "[1] 5-fold"), ("val_new", "[1] 검증 8건")):
        L += [f"## {title} — MLP(GPU)", "", "| 목표 | 앨리스 R² | 로컬 R² | 앨리스 MAE | 로컬 MAE |", "|---|---|---|---|---|"]
        for t, (r, m) in ga[sec]["mlp"].items():
            r2, m2 = gb[sec]["mlp"][t]
            L.append(f"| {t} | {r:.4f} | {r2:.4f} | {m:.3f} | {m2:.3f} |")
        L += ["", f"시간: 앨리스 {ga[sec]['sec']}초, 로컬 {gb[sec]['sec']}초", ""]
    m = gpa.merge(gpb, on="목표", suffixes=("_앨리스", "_로컬"))
    L += ["## [2] 50형상 GP(TorchGP) 5-fold", "", "| 목표 | 앨리스 R² | 로컬 R² | 앨리스 MAE | 로컬 MAE |", "|---|---|---|---|---|"]
    for _, r in m.iterrows():
        L.append(f"| {r['목표']} | {r['CV_R2_앨리스']:.4f} | {r['CV_R2_로컬']:.4f} | {r['CV_MAE_앨리스']:.3f} | {r['CV_MAE_로컬']:.3f} |")
    L += ["", f"시간 합계: 앨리스 {gpa['초'].sum():.0f}초, 로컬 {gpb['초'].sum():.0f}초", ""]
    if swa is not None:
        L += ["## [3] 50형상 모델 비교 (앨리스)", "", "```", swa.to_string(index=False), "```", ""]
    pa, pb = a / "precision_gpu_summary.json", b / "precision_gpu_summary.json"
    if pa.exists():
        ja = json.loads(pa.read_text(encoding="utf-8"))
        jb = json.loads(pb.read_text(encoding="utf-8")) if pb.exists() else None
        kb = {(r["n"], r["모델"]): r for r in jb["표"]} if jb else {}
        L += [f"## [4] 데이터 양 결정 실험 (반복 앨리스 {ja['반복']}" + (f", 로컬 {jb['반복']}" if jb else "") + ")", "",
              "| n | 모델 | 평균오차 중앙 앨리스 | 로컬 | 정답률 평균 앨리스 | 로컬 | 위험오판 평균 앨리스 | 로컬 | 앨리스 초 | 로컬 초 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in ja["표"]:
            q = kb.get((r["n"], r["모델"]))
            f = lambda x, k, s: "-" if x is None else f"{x[k][s]:.2f}"
            L.append(f"| {r['n']} | {r['모델']} | {r['9응력_MAPE_%']['중앙']:.2f} | {f(q, '9응력_MAPE_%', '중앙')} | {r['정답률_%']['평균']:.1f} | "
                     f"{f(q, '정답률_%', '평균')} | {r['위험오판']['평균']:.2f} | {f(q, '위험오판', '평균')} | {r['초']} | {q['초'] if q else '-'} |")
        L += ["", f"합계 시간: 앨리스 {ja['합계_초']}초" + (f", 로컬 {jb['합계_초']}초" if jb else ""), ""]
    txt = "\n".join(L)
    (a / "비교_로컬3060.md").write_text(txt, encoding="utf-8")
    if not quiet:
        print(txt)
    return a / "비교_로컬3060.md"


if __name__ == "__main__":
    main()

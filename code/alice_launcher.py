"""앨리스(엘리스AI클라우드) GPU 실행기 — 버튼 하나로 업로드 → 실행 → 감시 → 결과 받기 → 로컬 비교.

강사 2일차 자료(run_full.py / run_full_gui.py)와 같은 방식: Windows 기본 OpenSSH(ssh·scp)로
엘리스 인스턴스(호스트·포트·사용자·PEM 키, 엘리스 대시보드에서 확인)에 접속한다.

v2 (2026-12-17): 반출 데이터 보호 — 올리는 묶음은 열 최소화·정규화·가명화한 데이터 + 코드를 AES-256-GCM 으로 암호화한
lpm_kit_v2.enc 와 run_secure.py 두 파일뿐이다. 묶음 키는 파일에 저장하지 않고 실행할 때 입력받아 ssh 표준입력으로만 넘긴다
(명령줄·로그·설정 파일에 남지 않음). 원격에서는 복호화한 평문을 작업이 끝나면 지우고, 결과도 같은 키로 암호화해 내려받는다.

하는 일 (원격 폴더 ~/lpm_elice):
  1 접속 확인      ssh 로 GPU 이름·Python 버전 확인
  2 패키지 확인    numpy·pandas·scikit-learn·torch·cryptography 가 없으면 pip 로 설치, torch CUDA 확인
  3 묶음 올리기    lpm_kit_v2.enc + run_secure.py 업로드 → 원격 SHA-256 이 로컬과 같은지 확인
  4 실행           run_secure.py start (키는 표준입력) → 복호화·실행을 백그라운드로(접속이 끊겨도 원격 작업은 계속)
  5 진행 감시      10초마다 로그를 받아 화면에 표시
  6 결과 받기      암호화된 결과(.enc)와 해시를 내려받아 해시 확인 → 복호화 → 앨리스_결과/ 에 풀기 → 원격 폴더 삭제
  7 비교·그림      (내부 복원 정보가 있으면) 원래 단위로 복원·채점(restore_score) → 로컬 RTX 3060 결과와 비교표·그림

쓰는 법:
  화면:  LPM_앨리스_GPU실행기.exe  (또는 python alice_launcher.py)
  명령:  python alice_launcher.py --cli --host H --port P --user elicer --pem KEY.pem --key-file 키파일 [--quick] [--no-cpu4]
         (--no-cpu4: [8] [4] 전체 CPU 실측을 뺌 — 앨리스 시간이 빠듯할 때)
         (--key-file 이 없으면 환경변수 LPM_KIT_KEY, 그것도 없으면 키를 가려서 묻는다)
  이어 받기(접속이 끊겼을 때): 화면의 [이어 받기] 또는 --cli --resume
시험용: --local-sim <폴더> 는 ssh 대신 이 PC 의 bash 로 같은 명령을 돌린다(엘리스 없이 흐름 시험).
PEM 키 내용과 묶음 키는 저장하지 않는다. 접속 설정(호스트·포트·사용자·PEM 파일 경로)만 앨리스_접속설정.json 에 남긴다.
"""
import json
import os
import queue
import shlex
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from datetime import datetime
from pathlib import Path

VERSION = "2.0 (2026-12-17)"
FROZEN = getattr(sys, "frozen", False)
BASE = Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parent
KIT = BASE / "lpm_kit_v2.enc"
RUNNER = BASE / "run_secure.py"
LOCAL_REF = BASE / "elice_gpu_run" / "results_local_RTX3060"
OUT_ROOT = BASE / "앨리스_결과"
CFG = BASE / "앨리스_접속설정.json"
STATE = BASE / "앨리스_진행상태.json"
RDIR = "lpm_elice"
NOWIN = 0x08000000 if os.name == "nt" else 0
STEPS = ["접속 확인", "패키지 확인", "묶음 올리기", "실행 시작", "진행 감시", "결과 받기", "비교·그림"]


def _ssh_exe(name):
    p = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "OpenSSH" / f"{name}.exe"
    return str(p) if p.exists() else (shutil.which(name) or name)


class StepError(Exception):
    pass


# ---------------------------------------------------------------- 접속 방식
class SSH:
    def __init__(self, host, port, user, pem):
        self.host, self.port, self.user, self.pem = host.strip(), int(port), user.strip(), Path(pem).expanduser()
        self.where = f"{self.user}@{self.host}:{self.port}"

    def _opts(self):
        o = ["-o", "ConnectTimeout=20", "-o", "StrictHostKeyChecking=accept-new", "-o", "BatchMode=yes",
             "-o", "ServerAliveInterval=15", "-o", f"UserKnownHostsFile={(BASE / 'known_hosts').as_posix()}"]
        if str(self.pem):
            o += ["-i", str(self.pem.resolve())]
        return o

    pid_check = True

    def run(self, cmd, timeout=120, input=None):
        c = [_ssh_exe("ssh"), "-p", str(self.port)] + self._opts() + [f"{self.user}@{self.host}", cmd]
        r = subprocess.run(c, capture_output=True, timeout=timeout, creationflags=NOWIN,
                           input=input, stdin=None if input is not None else subprocess.DEVNULL)
        return r.returncode, r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace")

    def put(self, local, remote, timeout=600):
        c = [_ssh_exe("scp"), "-P", str(self.port)] + self._opts() + [str(local), f"{self.user}@{self.host}:{remote}"]
        r = subprocess.run(c, capture_output=True, timeout=timeout, creationflags=NOWIN)
        return r.returncode, r.stderr.decode("utf-8", "replace")

    def get(self, remote, local, timeout=600):
        c = [_ssh_exe("scp"), "-P", str(self.port)] + self._opts() + [f"{self.user}@{self.host}:{remote}", str(local)]
        r = subprocess.run(c, capture_output=True, timeout=timeout, creationflags=NOWIN)
        return r.returncode, r.stderr.decode("utf-8", "replace")


class LocalSim:
    """시험용: 원격 홈 = 이 PC 의 폴더, 명령은 Git bash 로."""

    def __init__(self, home):
        self.home = Path(home).resolve(); self.home.mkdir(parents=True, exist_ok=True)
        self.where = f"로컬 모의({self.home})"
        self.bash = shutil.which("bash") or r"C:\Program Files\Git\bin\bash.exe"

    pid_check = False   # Windows PID 는 bash 의 kill -0 으로 못 본다 → 끝 표시 파일(.done)만 본다

    def run(self, cmd, timeout=120, input=None):
        # 파이프 대신 임시 파일: Windows 에서는 백그라운드 자식이 파이프 핸들을 물려받아 communicate 가 끝나지 않는다
        import tempfile
        env = dict(os.environ, HOME=str(self.home), PYTHONIOENCODING="utf-8")
        with tempfile.TemporaryFile() as fo, tempfile.TemporaryFile() as fe, tempfile.TemporaryFile() as fi:
            if input is not None:
                fi.write(input); fi.seek(0)
            r = subprocess.run([self.bash, "-c", cmd], cwd=self.home, stdout=fo, stderr=fe,
                               stdin=fi if input is not None else subprocess.DEVNULL,
                               timeout=timeout, env=env, creationflags=NOWIN, close_fds=True)
            fo.seek(0); fe.seek(0)
            return r.returncode, fo.read().decode("utf-8", "replace"), fe.read().decode("utf-8", "replace")

    def put(self, local, remote, timeout=600):
        shutil.copy2(local, self.home / remote); return 0, ""

    def get(self, remote, local, timeout=600):
        shutil.copy2(self.home / remote, local); return 0, ""


def hint(err):
    e = err.lower()
    if "unprotected private key" in e or "bad permissions" in e:
        return ("PEM 키 파일 권한이 너무 넓다. PowerShell 에서 한 번 실행: "
                'icacls "<키 파일>" /inheritance:r /grant:r "$($env:USERNAME):R"')
    if "permission denied" in e:
        return "키 또는 사용자 이름이 맞지 않는다. 엘리스 대시보드의 사용자(보통 elicer)와 내려받은 PEM 키를 확인."
    if "timed out" in e or "refused" in e or "could not resolve" in e or "no route" in e:
        return "인스턴스가 꺼져 있거나 포트가 바뀌었다. 엘리스 대시보드에서 실행 중인지, 접속 정보(호스트·포트)를 다시 확인."
    if "host key verification failed" in e or "remote host identification has changed" in e:
        return f"서버 키가 바뀌었다(인스턴스를 새로 만든 경우). {BASE / 'known_hosts'} 파일을 지우고 다시 시도."
    return ""


# ---------------------------------------------------------------- 실행 흐름
class Pipeline:
    def __init__(self, tr, key, py="python3", quick=False, log=print, step=lambda i, s: None, cpu4=True):
        self.tr, self.key, self.py, self.quick, self.log, self.step, self.cpu4 = tr, key, py, quick, log, step, cpu4
        self.stop_flag = False
        self.result_dir = None
        sim = isinstance(tr, LocalSim)       # 로컬 모의 결과는 앨리스 결과 폴더·진행 기록과 섞지 않는다
        self.out_root = BASE / "로컬모의_결과" if sim else OUT_ROOT
        self.state = BASE / "로컬모의_진행상태.json" if sim else STATE

    def _run(self, cmd, timeout=120, what="", input=None):
        try:
            rc, out, err = self.tr.run(cmd, timeout, input=input)
        except subprocess.TimeoutExpired:
            raise StepError(f"{what} 시간 초과({timeout}초). 접속이 느리거나 끊겼다.")
        if rc != 0:
            h = hint(err)
            raise StepError(f"{what} 실패(코드 {rc}): {(err or out).strip()[-400:]}" + (f"\n  → {h}" if h else ""))
        return out

    def check(self):
        self.step(0, "run")
        out = self._run(f"echo CONNECT_OK; (nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo NO_GPU); "
                        f"{self.py} -c \"import sys;print('Python', sys.version.split()[0])\"", 60, "접속")
        lines = [x.strip() for x in out.splitlines() if x.strip()]
        if "CONNECT_OK" not in lines:
            raise StepError("접속은 됐지만 응답이 이상하다: " + out[:200])
        gpu = next((x for x in lines if x not in ("CONNECT_OK",) and not x.startswith("Python")), "?")
        pyv = next((x for x in lines if x.startswith("Python")), "Python ?")
        self.log(f"  접속: {self.tr.where}", "ok")
        self.log(f"  GPU: {gpu}   {pyv}", "ok" if gpu != "NO_GPU" else "err")
        self.step(0, "ok")
        return gpu, pyv

    def packages(self):
        self.step(1, "run")
        miss = self._run(f"{self.py} -c \"import importlib.util as u;print(' '.join(m for m in ['numpy','pandas','sklearn','torch','cryptography'] "
                         f"if u.find_spec(m) is None))\"", 120, "패키지 확인").strip().split()
        if miss:
            names = " ".join({"sklearn": "scikit-learn"}.get(m, m) for m in miss)
            self.log(f"  없는 패키지: {' '.join(miss)} → 설치: pip install {names} (몇 분 걸릴 수 있음)", "info")
            self._run(f"{self.py} -m pip install -q {names}", 1800, "패키지 설치")
        cu = self._run(f"{self.py} -c \"import torch;print(torch.__version__, torch.cuda.is_available(), "
                       f"torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')\"", 180, "torch 확인").strip()
        self.log(f"  torch {cu}", "ok")
        if " True " not in f" {cu} ":
            raise StepError("torch 가 GPU(CUDA)를 못 쓴다. GPU 인스턴스인지(엘리스 대시보드의 인스턴스 종류) 확인. CPU 결과는 GPU 증빙이 안 된다.")
        self.step(1, "ok")

    def need_key(self):
        if not self.key:
            raise StepError("묶음 키가 비어 있다. 키를 넣거나 [키 파일…] 로 고르세요.")

    def upload(self):
        self.step(2, "run")
        self.need_key()
        for f in (KIT, RUNNER):
            if not f.exists():
                raise StepError(f"실행 묶음 파일이 없다: {f}")
        import run_secure as RS
        RS.decrypt(KIT.read_bytes(), self.key)          # 키가 맞는지 올리기 전에 로컬에서 확인
        self._run(f"mkdir -p {RDIR}", 60, "원격 폴더 만들기")
        for f in (KIT, RUNNER):
            rc, err = self.tr.put(f, f"{RDIR}/{f.name}")
            if rc != 0:
                h = hint(err)
                raise StepError(f"업로드 실패({f.name}): {err.strip()[-300:]}" + (f"\n  → {h}" if h else ""))
        out = self._run(f"cd {RDIR} && {self.py} -c \"import hashlib,sys;[print(f, hashlib.sha256(open(f,'rb').read()).hexdigest()) "
                        f"for f in sys.argv[1:]]\" {KIT.name} {RUNNER.name}", 120, "원격 해시")
        remote = dict(x.split() for x in out.splitlines() if x.strip())
        for f in (KIT, RUNNER):
            loc = RS.sha256_file(f)
            if remote.get(f.name) != loc:
                raise StepError(f"올린 파일 해시가 다르다({f.name}): 로컬 {loc[:16]} / 원격 {str(remote.get(f.name))[:16]}")
        self.log(f"  올림: {KIT.name} ({KIT.stat().st_size / 1024:.0f} KB, 암호화) + {RUNNER.name} → ~/{RDIR}/  SHA-256 일치 "
                 f"({RS.sha256_file(KIT)[:16]}…)", "ok")
        self.step(2, "ok")

    def start(self):
        self.step(3, "run")
        name = f"results_elice_{datetime.now():%Y%m%d_%H%M}" + ("_quick" if self.quick else "")
        flag = (" --quick" if self.quick else "") + ("" if self.cpu4 else " --no-cpu4")
        out = self._run(f"cd {RDIR} && {self.py} -u -X utf8 run_secure.py start --name {name}{flag}", 120, "실행 시작",
                        input=(self.key + "\n").encode("utf-8"))
        pid = next((x.split("=", 1)[1].strip() for x in out.splitlines() if x.startswith("PID=")), "")
        if not pid:
            raise StepError("원격 실행 번호(PID)를 못 받았다: " + out[:200])
        st = {"name": name, "pid": pid, "quick": self.quick, "시작": datetime.now().isoformat(timespec="seconds"), "where": self.tr.where}
        self.state.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
        self.log(f"  원격 실행 시작: {name} (PID {pid}). 이제 접속이 끊겨도 원격 작업은 계속된다.", "ok")
        self.step(3, "ok")
        return st

    def watch(self, st):
        self.step(4, "run")
        name, pid, n, fails, t0, gone = st["name"], st["pid"], 0, 0, time.time(), 0
        while not self.stop_flag:
            try:
                out = self._run(f"cd {RDIR} && tail -n +{n + 1} {name}.out; echo @@END_OF_TAIL@@; "
                                f"(test -f {name}.done && echo STATE=END) || (kill -0 {pid} 2>/dev/null && echo STATE=RUN || echo STATE=GONE)",
                                60, "로그 받기")
                fails = 0
            except (StepError, subprocess.TimeoutExpired) as e:
                fails += 1
                self.log(f"  (로그 받기 실패 {fails}회 — 원격 작업은 계속됨) {str(e)[:160]}", "err")
                if fails >= 6:
                    raise StepError("접속이 계속 끊긴다. 원격 작업은 계속되고 있으니 나중에 [이어 받기] 로 결과만 받으면 된다.")
                time.sleep(15); continue
            body, _, tail = out.partition("@@END_OF_TAIL@@")
            new = body.splitlines()
            if body.endswith("\n") or not new:
                pass
            for ln in new:
                self.log("  │ " + ln, "head" if ln.startswith("[") else "dim")
            n += len(new)
            gone = gone + 1 if "STATE=GONE" in tail and getattr(self.tr, "pid_check", True) else 0
            if gone >= 6:
                raise StepError("원격 실행이 끝 표시 없이 사라졌다(오류로 멈춤). 위 로그의 마지막 줄을 확인.")
            if "STATE=END" in tail:
                full = self._run(f"cd {RDIR} && cat {name}.out", 60, "로그 받기")
                if "결과 폴더:" not in full:
                    raise StepError("원격 실행이 끝났지만 완료 표시가 없다(오류로 멈춤). 위 로그의 마지막 줄을 확인.")
                self.log(f"  원격 실행 완료 ({(time.time() - t0) / 60:.1f}분 감시)", "ok")
                self.step(4, "ok")
                return
            time.sleep(10)
        raise StepError("사용자가 감시를 멈췄다(원격 작업은 계속됨). [이어 받기] 로 다시 볼 수 있다.")

    def fetch(self, st):
        self.step(5, "run")
        self.need_key()
        import run_secure as RS
        name = st["name"]
        self.out_root.mkdir(exist_ok=True)
        le, lh = self.out_root / f"{name}.enc", self.out_root / f"{name}.sha256"
        for r, l in ((f"{RDIR}/{name}.enc", le), (f"{RDIR}/{name}.sha256", lh)):
            rc, err = self.tr.get(r, l)
            if rc != 0:
                raise StepError("내려받기 실패: " + err.strip()[-300:])
        want, got = lh.read_text(encoding="utf-8").split()[0], RS.sha256_file(le)
        if want != got:
            raise StepError(f"결과 해시가 다르다: 원격 {want[:16]} / 받은 파일 {got[:16]} — 다시 받기")
        self.log(f"  결과 해시 확인: SHA-256 {got[:16]}… 일치", "ok")
        RS.unzip_bytes(RS.decrypt(le.read_bytes(), self.key), self.out_root)
        self.result_dir = self.out_root / name
        self.tr.get(f"{RDIR}/{name}.out", self.result_dir / "원격_표준출력.txt")
        files = sorted(p.name for p in self.result_dir.iterdir())
        self.log(f"  받음·복호화: {self.result_dir}  ({len(files)}개)", "ok")
        cleaned = False
        try:
            cleaned = "CLEANED" in self._run(f"cd ~ && rm -rf -- {RDIR} && echo CLEANED", 120, "원격 정리")
            self.log(f"  원격 폴더 ~/{RDIR} 삭제(암호 묶음·결과·로그). 남은 일: 엘리스 대시보드에서 인스턴스 정지 → 삭제", "ok")
        except StepError as e:
            self.log(f"  원격 정리 실패 — 직접 지울 것: {e}", "err")
        rec = {"결과폴더": name, "받은_시각": datetime.now().isoformat(timespec="seconds"), "접속": self.tr.where,
               "올린_묶음_sha256": RS.sha256_file(KIT), "올리기_해시": "실행기 올리기 단계에서 원격 해시와 일치 확인(다르면 실행하지 않음)",
               "결과_sha256": got, "결과_해시_일치": True, "원격_평문_삭제": any("평문 작업 폴더 삭제" in ln and "없음 확인" in ln for ln in
                             (self.result_dir / "원격_표준출력.txt").read_text(encoding="utf-8", errors="replace").splitlines())
               if (self.result_dir / "원격_표준출력.txt").exists() else None,
               "원격_폴더_삭제": cleaned, "인스턴스_삭제": "사용자가 엘리스 대시보드에서 직접 함 — run_21.py --instance-deleted 로 확인"}
        (self.result_dir / "반출기록.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        self.step(5, "ok")

    def compare(self):
        self.step(6, "run")
        d = self.result_dir
        if (BASE / "_내부_복원정보" / "복원정보.json").exists():
            try:
                os.environ["LPM_ALICE_BASE"] = str(BASE)
                import restore_score
                restore_score.main([str(d)])
                self.log(f"  원래 단위 복원·채점: {d / '복원_요약.md'}", "ok")
            except Exception as e:
                self.log(f"  복원 실패: {type(e).__name__} {e}", "err")
        else:
            self.log("  내부 복원 정보가 없는 PC — 결과는 정규화 값. 내부 PC 에서 restore_score.py 로 복원.", "err")
        try:
            import compare_elice
            compare_elice.main([str(d), str(LOCAL_REF)], quiet=True)
            self.log(f"  비교표: {d / '비교_로컬3060.md'}", "ok")
        except Exception as e:
            self.log(f"  비교표 실패: {type(e).__name__} {e}", "err")
        try:
            if (d / "precision_gpu_summary.json").exists():
                import make_fig_precision
                p = make_fig_precision.make(d, d / "fig_정밀도_학습수곡선_앨리스.png")
                self.log(f"  그림(앨리스 값): {p}", "ok")
        except Exception as e:
            self.log(f"  그림 실패: {type(e).__name__} {e}", "err")
        env = json.loads((d / "env.json").read_text(encoding="utf-8")) if (d / "env.json").exists() else {}
        self.log(f"  실행 GPU: {env.get('gpu', '?')} · torch {env.get('torch', '?')} · {env.get('시각', '')}", "ok")
        self.step(6, "ok")

    def full(self):
        self.check(); self.packages(); self.upload()
        st = self.start(); self.watch(st); self.fetch(st); self.compare()
        return self.result_dir

    def resume(self):
        if not self.state.exists():
            raise StepError(f"이어 받을 실행 기록이 없다({self.state.name}).")
        st = json.loads(self.state.read_text(encoding="utf-8"))
        self.log(f"  이어 받기: {st['name']} (PID {st['pid']}, 시작 {st['시작']})", "info")
        self.check()
        for i in (1, 2, 3):
            self.step(i, "skip")
        self.watch(st); self.fetch(st); self.compare()
        return self.result_dir


def read_key(a):
    if a.get("key"):
        return a["key"]
    if a.get("key_file"):
        return Path(a["key_file"]).expanduser().read_text(encoding="utf-8").strip()
    if os.environ.get("LPM_KIT_KEY"):
        return os.environ["LPM_KIT_KEY"]
    import getpass
    return getpass.getpass("묶음 키: ")


def make_transport(a):
    if a.get("local_sim"):
        return LocalSim(a["local_sim"])
    if not a.get("pem") or not Path(a["pem"]).expanduser().exists():
        raise StepError(f"PEM 키 파일이 없다: {a.get('pem')}")
    return SSH(a["host"], a["port"], a["user"], a["pem"])


# ---------------------------------------------------------------- 화면
def gui(args):
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox

    cfg = {"host": "central-01.tcp.tunnel.elice.io", "port": "", "user": "elicer",
           "pem": str(Path.home() / "Downloads" / "my-elice.pem")}
    if CFG.exists():
        try:
            cfg.update(json.loads(CFG.read_text(encoding="utf-8")))
        except Exception:
            pass
    root = tk.Tk()
    S = max(1.0, root.winfo_fpixels("1i") / 96)
    px = lambda v: int(v * S)
    root.title(f"LPM 앨리스 GPU 실행기 {VERSION}")
    root.geometry(f"{px(880)}x{px(820)}")
    root.minsize(px(760), px(640))
    st = ttk.Style(root); st.theme_use("clam")
    F, FB = ("Malgun Gothic", 10), ("Malgun Gothic", 10, "bold")
    st.configure(".", font=F)
    st.configure("TLabelframe.Label", font=FB, foreground="#1a365d")
    st.configure("Run.TButton", font=("Malgun Gothic", 12, "bold"), foreground="white", background="#2563eb", padding=px(8))
    st.map("Run.TButton", background=[("disabled", "#9db4d9"), ("active", "#1d4ed8")])

    hdr = tk.Frame(root, bg="#1a365d"); hdr.pack(fill="x")
    tk.Label(hdr, text="LPM 앨리스 GPU 실행기", fg="white", bg="#1a365d", font=("Malgun Gothic", 16, "bold")).pack(anchor="w", padx=px(14), pady=(px(10), 0))
    tk.Label(hdr, text="암호 묶음 올리기 → 앨리스 GPU 실행 → 진행 감시 → 암호 결과 받기·복원 → 로컬 3060 과 비교 (ssh · scp)",
             fg="#93b5e0", bg="#1a365d", font=F).pack(anchor="w", padx=px(14), pady=(0, px(10)))
    body = tk.Frame(root); body.pack(fill="both", expand=True, padx=px(10), pady=px(8))

    cf = ttk.LabelFrame(body, text="접속 정보 (엘리스 대시보드 → 인스턴스 → 접속 정보에서 확인)"); cf.pack(fill="x")
    V = {}
    for r, (k, lab, w) in enumerate((("host", "호스트", 40), ("port", "포트", 10), ("user", "사용자", 14))):
        ttk.Label(cf, text=lab + ":").grid(row=r, column=0, sticky="w", padx=px(6), pady=px(3))
        V[k] = tk.StringVar(value=str(cfg.get(k, ""))); ttk.Entry(cf, textvariable=V[k], width=w).grid(row=r, column=1, sticky="w", padx=px(6))
    ttk.Label(cf, text="PEM 키 파일:").grid(row=3, column=0, sticky="w", padx=px(6), pady=px(3))
    V["pem"] = tk.StringVar(value=cfg.get("pem", ""))
    ttk.Entry(cf, textvariable=V["pem"], width=56).grid(row=3, column=1, sticky="we", padx=px(6))

    def pick():
        p = filedialog.askopenfilename(title="PEM 키 파일", filetypes=[("PEM", "*.pem"), ("모든 파일", "*.*")])
        if p:
            V["pem"].set(p)
    ttk.Button(cf, text="찾기…", command=pick).grid(row=3, column=2, padx=px(4))
    ttk.Label(cf, text="묶음 키:").grid(row=4, column=0, sticky="w", padx=px(6), pady=px(3))
    KEY = tk.StringVar(value="")
    ttk.Entry(cf, textvariable=KEY, width=40, show="●").grid(row=4, column=1, sticky="w", padx=px(6))

    def pick_key():
        p = filedialog.askopenfilename(title="묶음 키 파일(내 PC 에만 있는 kit_key.txt)", filetypes=[("텍스트", "*.txt"), ("모든 파일", "*.*")])
        if p:
            KEY.set(Path(p).read_text(encoding="utf-8").strip())
    ttk.Button(cf, text="키 파일…", command=pick_key).grid(row=4, column=2, padx=px(4))
    ttk.Label(cf, text="(묶음 키는 저장하지 않음 — 실행할 때만 ssh 표준입력으로 넘김)", foreground="#64748b").grid(row=5, column=1, sticky="w", padx=px(6))
    cf.columnconfigure(1, weight=1)

    of = ttk.LabelFrame(body, text="실행 종류"); of.pack(fill="x", pady=px(6))
    mode = tk.StringVar(value="full")
    ttk.Radiobutton(of, text="본 실행 — [1]~[8] 전부 (학습·데이터 양 실험·재학습 기록·불확실성 보정·CPU 대 GPU 시간)", variable=mode, value="full").pack(anchor="w", padx=px(6))
    ttk.Radiobutton(of, text="빠른 점검 — [3] 빼고 나머지 작게 (환경 확인용)", variable=mode, value="quick").pack(anchor="w", padx=px(6), pady=(0, px(4)))
    cpu4 = tk.BooleanVar(value=True)
    ttk.Checkbutton(of, text="[8] 데이터 양 실험 [4] 전체를 CPU 로도 실행해 시간 실측 (로컬 기준 약 30분 더 걸림)", variable=cpu4).pack(anchor="w", padx=px(6), pady=(0, px(4)))

    sf = ttk.LabelFrame(body, text="진행 단계"); sf.pack(fill="x")
    marks = []
    for i, s in enumerate(STEPS):
        l = tk.Label(sf, text=f"○ {i + 1}. {s}", font=F, fg="#64748b"); l.grid(row=0, column=i, padx=px(5), pady=px(4)); marks.append(l)

    bf = tk.Frame(body); bf.pack(fill="x", pady=px(6))
    run_b = ttk.Button(bf, text="▶ 앨리스에서 실행", style="Run.TButton")
    run_b.pack(side="left", fill="x", expand=True)
    test_b = ttk.Button(bf, text="접속 시험"); test_b.pack(side="left", padx=px(4), ipady=px(6))
    res_b = ttk.Button(bf, text="이어 받기"); res_b.pack(side="left", padx=px(4), ipady=px(6))
    stop_b = ttk.Button(bf, text="감시 멈춤", state="disabled"); stop_b.pack(side="left", padx=px(4), ipady=px(6))
    open_b = ttk.Button(bf, text="결과 폴더", state="disabled"); open_b.pack(side="left", padx=px(4), ipady=px(6))

    note = tk.Label(body, text="결과를 받으면 원격 폴더는 자동 삭제 — 엘리스 대시보드에서 인스턴스를 정지 → 삭제 (데이터·요금)", fg="#b45309", font=FB)
    note.pack(side="bottom", anchor="w", pady=(px(4), 0))
    lf = ttk.LabelFrame(body, text="실행 로그"); lf.pack(fill="both", expand=True)
    box = tk.Text(lf, bg="#0f172a", fg="#e2e8f0", font=("Consolas", 10), wrap="word", state="disabled")
    sb = ttk.Scrollbar(lf, command=box.yview); box.configure(yscrollcommand=sb.set)
    sb.pack(side="right", fill="y"); box.pack(fill="both", expand=True, padx=px(4), pady=px(4))
    for t, c in (("info", "#93c5fd"), ("ok", "#86efac"), ("err", "#fca5a5"), ("head", "#fbbf24"), ("dim", "#cbd5e1")):
        box.tag_configure(t, foreground=c)

    q = queue.Queue(); state = {"pipe": None, "dir": None}

    def log(m, tag="info"):
        q.put(("log", m, tag))

    def step(i, s):
        q.put(("step", i, s))

    def pump():
        try:
            while True:
                k, a, b = q.get_nowait()
                if k == "log":
                    box.configure(state="normal"); box.insert("end", a + "\n", b); box.see("end"); box.configure(state="disabled")
                elif k == "step":
                    sym, col = {"run": ("◐", "#2563eb"), "ok": ("●", "#16a34a"), "err": ("✕", "#dc2626"), "skip": ("–", "#94a3b8")}[b]
                    marks[a].configure(text=f"{sym} {a + 1}. {STEPS[a]}", fg=col)
                elif k == "done":
                    for w in (run_b, test_b, res_b):
                        w.configure(state="normal")
                    stop_b.configure(state="disabled")
                    if state["dir"]:
                        open_b.configure(state="normal")
                    if a == "ok" and b:
                        messagebox.showinfo("완료", "앨리스 실행 결과를 받았습니다.\n\n" + str(b) +
                                            "\n\n엘리스 대시보드에서 인스턴스를 정지 → 삭제하세요.")
        except queue.Empty:
            pass
        root.after(150, pump)

    def go(kind):
        a = {k: v.get().strip() for k, v in V.items()}
        a["local_sim"] = args.get("local_sim")
        key = KEY.get().strip()
        if not a["local_sim"]:
            if not a["host"] or not a["port"].isdigit() or not a["user"]:
                log("[입력 오류] 호스트·포트(숫자)·사용자를 넣으세요.", "err"); return
            CFG.write_text(json.dumps({k: a[k] for k in ("host", "port", "user", "pem")}, ensure_ascii=False, indent=1), encoding="utf-8")
        for m, s in zip(marks, STEPS):
            m.configure(text=f"○ {STEPS.index(s) + 1}. {s}", fg="#64748b")
        for w in (run_b, test_b, res_b, open_b):
            w.configure(state="disabled")
        stop_b.configure(state="normal" if kind != "test" else "disabled")

        def work():
            cur = {"i": 0}

            def step2(i, s):
                cur["i"] = i; step(i, s)
            try:
                tr = make_transport(a)
                p = Pipeline(tr, key, py=args.get("py", "python3"), quick=(mode.get() == "quick"), log=log, step=step2, cpu4=cpu4.get())
                state["pipe"] = p
                log("=" * 60, "head"); log(f"  {dict(test='접속 시험', run='앨리스 실행', resume='이어 받기')[kind]}  {datetime.now():%H:%M:%S}", "head")
                if kind == "test":
                    p.check(); p.packages(); log("접속 시험 통과 — [앨리스에서 실행] 을 누르면 됩니다.", "ok"); q.put(("done", "test", None))
                    return
                d = p.full() if kind == "run" else p.resume()
                state["dir"] = d
                log(f"완료: {d}", "ok"); q.put(("done", "ok", d))
            except Exception as e:
                step(cur["i"], "err")
                log(f"[멈춤] {type(e).__name__}: {e}", "err"); q.put(("done", "err", None))

        threading.Thread(target=work, daemon=True).start()

    run_b.configure(command=lambda: go("run"))
    test_b.configure(command=lambda: go("test"))
    res_b.configure(command=lambda: go("resume"))
    stop_b.configure(command=lambda: state["pipe"] and setattr(state["pipe"], "stop_flag", True))
    open_b.configure(command=lambda: state["dir"] and os.startfile(state["dir"]))
    log("준비 완료.", "info")
    log("1) 엘리스에서 GPU 인스턴스를 실행하고, 대시보드의 접속 정보(호스트·포트)·PEM 키·묶음 키를 넣으세요.", "info")
    log("2) [접속 시험] 으로 GPU·패키지를 확인한 뒤 [▶ 앨리스에서 실행].", "info")
    log("3) 접속이 끊겨도 원격 작업은 계속됩니다. 다시 열고 [이어 받기] 로 결과만 받으면 됩니다.", "info")
    if STATE.exists():
        log(f"   (지난 실행 기록 있음: {json.loads(STATE.read_text(encoding='utf-8')).get('name')})", "dim")
    if args.get("local_sim"):
        log(f"   [시험 모드] ssh 대신 로컬 모의: {args['local_sim']}", "err")
    root.after(150, pump)
    root.mainloop()


def cli(args):
    def log(m, tag="info"):
        print(m, flush=True)
    p = Pipeline(make_transport(args), read_key(args), py=args.get("py", "python3"), quick=args.get("quick", False), log=log,
                 step=lambda i, s: print(f"── 단계 {i + 1}. {STEPS[i]}: {s}", flush=True), cpu4=not args.get("no_cpu4", False))
    d = p.resume() if args.get("resume") else p.full()
    print("완료:", d)


def parse(argv):
    a, i = {}, 0
    while i < len(argv):
        k = argv[i]
        if k in ("--cli", "--quick", "--resume", "--no-cpu4"):
            a[k[2:].replace("-", "_")] = True
        elif k in ("--host", "--port", "--user", "--pem", "--py", "--local-sim", "--key-file"):
            a[k[2:].replace("-", "_")] = argv[i + 1]; i += 1
        i += 1
    return a


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        if s and hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    sys.path.insert(0, str(BASE)); sys.path.insert(0, str(BASE.parent))
    A = parse(sys.argv[1:])
    try:
        cli(A) if A.get("cli") else gui(A)
    except StepError as e:
        print("[멈춤]", e); sys.exit(1)

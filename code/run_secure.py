"""앨리스 실행 묶음 v2 — 암호화된 묶음(lpm_kit_v2.enc)을 키로 풀어 실행하고, 결과를 다시 암호화한 뒤 평문을 지운다.

원격(엘리스 인스턴스)에 올리는 파일은 이 파일과 lpm_kit_v2.enc 두 개뿐이다. 키(암호문구)는 어느 파일에도 없고 실행할 때 입력받는다.
암호: AES-256-GCM, 키 유도 scrypt(n=2^15, r=8, p=1, 솔트 16바이트). 파일 형식 = 'LPMENC1' + 솔트 16 + nonce 12 + 암호문(태그 포함).

명령
  python3 run_secure.py start [--quick] [--name 이름] [--rep N] [--only 1,2]
      키를 표준입력으로 받아(실행기 exe 가 ssh 로 넘김) 묶음이 풀리는지 확인한 뒤, 실제 작업을 백그라운드로 띄우고 바로 끝난다.
      진행 로그: <이름>.out, 결과: <이름>.enc + <이름>.sha256, 끝 표시: <이름>.done(종료 코드)
  python3 run_secure.py run [--quick] [--name 이름] ...
      앞에서(포그라운드) 실행. 터미널이면 키를 가려서 묻고, 아니면 표준입력 첫 줄을 키로 읽는다(Jupyter 안내 참고).
  Jupyter 셀:  import run_secure; run_secure.jupyter()        (본 실행) / run_secure.jupyter(quick=True) (빠른 점검)
  python run_secure.py decrypt <결과.enc> <풀 폴더>          (내 PC 에서 결과 풀기)
  python run_secure.py encrypt-dir <폴더> <출력.enc>          (내 PC 에서 묶음 만들기 — make_kit_v2.py 가 부름)
실행 순서(원격): 복호화 → 작업 폴더(_work_<이름>)에 풀기 → elice_run.py → 결과 zip → 암호화 → 작업 폴더 삭제(성공·실패 모두).
필요 패키지: cryptography (없으면 pip install cryptography).
"""
import getpass
import hashlib
import io
import os
import secrets
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path

MAGIC = b"LPMENC1"
BASE = Path(__file__).resolve().parent
KIT = BASE / "lpm_kit_v2.enc"


def _key(pw, salt):
    from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
    return Scrypt(salt=salt, length=32, n=2 ** 15, r=8, p=1).derive(pw.encode("utf-8"))


def encrypt(data, pw):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    salt, nonce = secrets.token_bytes(16), secrets.token_bytes(12)
    return MAGIC + salt + nonce + AESGCM(_key(pw, salt)).encrypt(nonce, data, MAGIC)


def decrypt(blob, pw):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.exceptions import InvalidTag
    if blob[:len(MAGIC)] != MAGIC:
        raise SystemExit("암호 묶음 형식이 아니다")
    o = len(MAGIC)
    salt, nonce, ct = blob[o:o + 16], blob[o + 16:o + 28], blob[o + 28:]
    try:
        return AESGCM(_key(pw, salt)).decrypt(nonce, ct, MAGIC)
    except InvalidTag:
        raise SystemExit("키가 맞지 않거나 파일이 손상됐다(복호화 실패)")


def zip_dir(d, root_name=None):
    d = Path(d); buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(d.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                z.write(p, (Path(root_name) / p.relative_to(d)).as_posix() if root_name else p.relative_to(d).as_posix())
    return buf.getvalue()


def unzip_bytes(data, dest):
    dest = Path(dest); dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for m in z.namelist():
            if m.startswith("/") or ".." in Path(m).parts:
                raise SystemExit(f"압축 안 경로가 이상하다: {m}")
        z.extractall(dest)


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_pw():
    if sys.stdin is not None and sys.stdin.isatty():
        return getpass.getpass("묶음 키: ")
    pw = sys.stdin.readline().rstrip("\r\n")
    if not pw:
        raise SystemExit("키가 입력되지 않았다")
    return pw


def opts(av):
    keep, name, i = [], None, 0
    while i < len(av):
        a = av[i]
        if a == "--name":
            name = av[i + 1]; i += 2; continue
        if a in ("--rep", "--only"):
            keep += [a, av[i + 1]]; i += 2; continue
        if a in ("--quick", "--no-cpu4"):
            keep.append(a)
        i += 1
    name = name or f"results_elice_{datetime.now():%Y%m%d_%H%M}" + ("_quick" if "--quick" in keep else "")
    return name, keep


def run_job(pw, name, flags):
    py = sys.executable
    work = BASE / f"_work_{name}"
    ok, rc = False, 1
    try:
        data = decrypt(KIT.read_bytes(), pw)
        unzip_bytes(data, work)
        kit = work / "kit"
        out = work / "out" / name
        print(f"묶음 복호화 → {work.name}/ (평문, 끝나면 지움)", flush=True)
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        sys.stdout.flush()
        p = subprocess.Popen([py, "-u", "-X", "utf8", str(kit / "elice_run.py"), str(out)] + flags, cwd=str(kit), env=env,
                             stdin=subprocess.DEVNULL, stdout=sys.stdout, stderr=subprocess.STDOUT)
        rc = p.wait()
        if rc != 0 or not (out / "run.log").exists():
            print(f"오류로 멈춤: elice_run.py 종료 코드 {rc}", flush=True)
            rc = rc or 1
            return rc
        enc = BASE / f"{name}.enc"
        enc.write_bytes(encrypt(zip_dir(out, name), pw))
        h = sha256_file(enc)
        (BASE / f"{name}.sha256").write_text(f"{h}  {enc.name}\n", encoding="utf-8")
        print(f"결과 암호화: {enc.name} ({enc.stat().st_size / 1024:.0f} KB) SHA-256 {h}", flush=True)
        ok, rc = True, 0
        return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)
        print(f"평문 작업 폴더 삭제: {work.name} ({'없음 확인' if not work.exists() else '남음 — 직접 지울 것'})", flush=True)
        if ok:
            print(f"결과 폴더: {name}.enc", flush=True)
        (BASE / f"{name}.done").write_text(f"{rc}\n", encoding="utf-8")


def jupyter(quick=False, name=None, rep=None, only=None, cpu4=True):
    """Jupyter 셀에서: import run_secure; run_secure.jupyter()  — 키를 가려서 묻고 진행 로그를 셀에 찍는다."""
    pw = getpass.getpass("묶음 키: ")
    decrypt(KIT.read_bytes(), pw)
    av = (["--quick"] if quick else []) + (["--name", name] if name else []) + (["--rep", str(rep)] if rep else []) + (["--only", only] if only else []) + ([] if cpu4 else ["--no-cpu4"])
    p = subprocess.Popen([sys.executable, "-u", "-X", "utf8", str(Path(__file__).resolve()), "run"] + av, cwd=str(BASE),
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    p.stdin.write(pw + "\n"); p.stdin.close()
    for ln in p.stdout:
        print(ln, end="", flush=True)
    return p.wait()


def main(av):
    if not av:
        print(__doc__); return 2
    cmd, rest = av[0], av[1:]
    if cmd == "start":
        name, flags = opts(rest)
        pw = read_pw()
        decrypt(KIT.read_bytes(), pw)          # 키 확인(틀리면 여기서 멈춤)
        log = open(BASE / f"{name}.out", "w", encoding="utf-8")
        kw = {"start_new_session": True} if os.name != "nt" else {"creationflags": 0x00000008 | 0x00000200}
        p = subprocess.Popen([sys.executable, "-u", "-X", "utf8", str(Path(__file__).resolve()), "child", name] + flags,
                             cwd=str(BASE), stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, **kw)
        p.stdin.write((pw + "\n").encode("utf-8")); p.stdin.close()
        print(f"NAME={name}"); print(f"PID={p.pid}")
        return 0
    if cmd == "child":
        name, flags = rest[0], rest[1:]
        pw = sys.stdin.readline().rstrip("\r\n")
        return run_job(pw, name, flags)
    if cmd == "run":
        name, flags = opts(rest)
        return run_job(read_pw(), name, flags)
    if cmd == "decrypt":
        src, dest = Path(rest[0]), Path(rest[1])
        unzip_bytes(decrypt(src.read_bytes(), read_pw()), dest)
        print(f"풀림: {dest}"); return 0
    if cmd == "encrypt-dir":
        src, dst = Path(rest[0]), Path(rest[1])
        dst.write_bytes(encrypt(zip_dir(src, "kit"), read_pw()))
        print(f"암호화: {dst} SHA-256 {sha256_file(dst)}"); return 0
    print(__doc__); return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

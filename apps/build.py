"""Prepare the desktop apps for `tauri build` (CI runs this; it also works locally).

    python apps/build.py [potionmaster spinner launcher] [--no-python]

For each app: copy apps/shared into ui/shared, render the icon source PNG from apps/shared/art.json, and (apps that
run SNAPE code) put a private Python into src-tauri/res/py: python-build-standalone for this OS/CPU with numpy
(+ tokenizers for Spinner) installed inside it, never into a global Python, plus the SNAPE sources in res/snape.
"""
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

APPS = Path(__file__).resolve().parent
ROOT = APPS.parent
ICON = {'potionmaster': 'potionmaster', 'spinner': 'spinner', 'launcher': 'snape'}
PKGS = {'potionmaster': ['numpy<3'], 'spinner': ['numpy<3', 'tokenizers>=0.20,<1']}   # tokenizers 1.0 dropped Tokenizer.encode
SOURCES = ['compiler/potionmaster', 'compiler/hfio.py', 'compiler/pm_cli.py', 'spinner/spinner.py', 'spinner/sp_cli.py']
PY = '3.12'


def triple():
    m = platform.machine().lower()
    arm = m in ('arm64', 'aarch64')
    if sys.platform == 'win32':
        return 'x86_64-pc-windows-msvc'
    if sys.platform == 'darwin':
        return 'aarch64-apple-darwin' if arm else 'x86_64-apple-darwin'
    return ('aarch64' if arm else 'x86_64') + '-unknown-linux-gnu'


def gh(url):
    r = urllib.request.Request(url, headers={'User-Agent': 'snape-build', 'Accept': 'application/vnd.github+json'})
    if os.environ.get('GITHUB_TOKEN'):
        r.add_header('Authorization', f"Bearer {os.environ['GITHUB_TOKEN']}")
    return urllib.request.urlopen(r, timeout=120)


def standalone_python(dest):
    """Unpack the newest python-build-standalone CPython PY 'install_only_stripped' build for this machine."""
    cache = ROOT / 'build' / 'pbs'
    cache.mkdir(parents=True, exist_ok=True)
    t = triple()
    rel = json.load(gh('https://api.github.com/repos/astral-sh/python-build-standalone/releases/latest'))
    want = [a for a in rel['assets'] if a['name'].startswith(f'cpython-{PY}.') and a['name'].endswith(f'{t}-install_only_stripped.tar.gz')]
    if not want:
        raise SystemExit(f'no python-build-standalone {PY} build for {t} in {rel["tag_name"]}')
    a = want[0]
    tgz = cache / a['name']
    if not tgz.exists():
        print('downloading', a['name'])
        with gh(a['browser_download_url']) as r, open(tgz, 'wb') as f:
            shutil.copyfileobj(r, f)
    if dest.exists():
        shutil.rmtree(dest)
    tmp = dest.parent / '_py'
    shutil.rmtree(tmp, ignore_errors=True)
    with tarfile.open(tgz) as z:
        z.extractall(tmp, filter='tar') if hasattr(tarfile, 'data_filter') else z.extractall(tmp)
    (tmp / 'python').rename(dest)
    tmp.rmdir()
    return dest / ('python.exe' if sys.platform == 'win32' else 'bin/python3')


def prepare(app, with_python=True):
    d = APPS / app
    ui_shared = d / 'ui' / 'shared'
    shutil.rmtree(ui_shared, ignore_errors=True)
    shutil.copytree(APPS / 'shared', ui_shared, ignore=shutil.ignore_patterns('*.py', '__pycache__'))
    sys.path.insert(0, str(APPS / 'shared'))
    import art
    (d / 'src-tauri' / 'icon-src.png').write_bytes(art.render(ICON[app], scale=40))
    if app not in PKGS or not with_python:
        return
    res = d / 'src-tauri' / 'res'
    exe = standalone_python(res / 'py')
    subprocess.run([str(exe), '-I', '-m', 'pip', 'install', '--no-cache-dir', '--no-warn-script-location', '--disable-pip-version-check', *PKGS[app]], check=True)
    for junk in ('tcl', 'share', 'include', 'lib/tcl8.6', 'lib/tk8.6', 'Lib/idlelib', 'Lib/tkinter', 'lib/python3.12/idlelib',
                 'lib/python3.12/tkinter', 'lib/python3.12/test', 'Lib/test'):
        shutil.rmtree(res / 'py' / junk, ignore_errors=True)   # GUI toolkits and the test suite: not used, ~40 MB
    snape = res / 'snape'
    shutil.rmtree(snape, ignore_errors=True)
    for s in SOURCES:
        src, dst = ROOT / s, snape / s
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__', 'tests')) if src.is_dir() else shutil.copy2(src, dst)
    r = subprocess.run([str(exe), '-I', '-c', 'import numpy, sys; print(sys.prefix, numpy.__version__)'], capture_output=True, text=True, check=True)
    print(app, 'python ok:', r.stdout.strip())
    if 'tokenizers' in ' '.join(PKGS[app]):   # the API Spinner uses, on a tiny in-memory tokenizer
        chk = ('from tokenizers import Tokenizer, models, pre_tokenizers;'
               't = Tokenizer(models.WordLevel({"a": 0, "b": 1}, unk_token="a")); t.pre_tokenizer = pre_tokenizers.Whitespace();'
               'assert t.encode("b a").ids == [1, 0] and t.decode([1]) == "b" and t.token_to_id("b") == 1; print("tokenizers ok")')
        subprocess.run([str(exe), '-I', '-c', chk], check=True)


if __name__ == '__main__':
    names = [a for a in sys.argv[1:] if not a.startswith('--')] or ['potionmaster', 'spinner', 'launcher']
    for a in names:
        prepare(a, '--no-python' not in sys.argv)
        print('prepared', a)

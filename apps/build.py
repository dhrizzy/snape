"""Prepare the desktop apps for `tauri build` (CI runs this; it also works locally).

    python apps/build.py [potionmaster spinner launcher]

For each app: copy apps/shared into ui/shared and write the Tauri icon set from apps/shared/art.json. The engines
are Rust crates (crates/potion, crates/spin) linked into the apps, so nothing else is bundled: no Python.
"""
import shutil
import sys
from pathlib import Path

APPS = Path(__file__).resolve().parent
ICON = {'potionmaster': 'potionmaster', 'spinner': 'spinner', 'launcher': 'snape'}


def prepare(app):
    d = APPS / app
    ui_shared = d / 'ui' / 'shared'
    shutil.rmtree(ui_shared, ignore_errors=True)
    shutil.copytree(APPS / 'shared', ui_shared, ignore=shutil.ignore_patterns('*.py', '__pycache__'))
    sys.path.insert(0, str(APPS / 'shared'))
    import art
    art.icons(ICON[app], d / 'src-tauri' / 'icons')


if __name__ == '__main__':
    for a in [a for a in sys.argv[1:] if not a.startswith('--')] or ['potionmaster', 'spinner', 'launcher']:
        prepare(a)
        print('prepared', a)

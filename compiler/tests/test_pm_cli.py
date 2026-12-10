"""pm_cli (desktop app backend): plans a real MoE config from its config.json and reports bad input as JSON."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run(*args):
    r = subprocess.run([sys.executable, str(ROOT / 'compiler' / 'pm_cli.py'), *args], capture_output=True, text=True, timeout=900)
    return r.returncode, json.loads(r.stdout.strip().splitlines()[-1])


def test_plan_images_and_errors():
    code, p = run('plan', str(ROOT / 'sim/configs/Qwen_Qwen3-30B-A3B.json'), '--ctx', '256')
    assert code == 0, p
    assert p['family'] == 'qwen3_moe' and p['weight_gb'] > 10 and p['instr'] > 0
    assert len(p['perf']) == 6 and all(r['tok_s'] > 0 for r in p['perf'])
    assert run('images')[0] == 0
    code, e = run('plan', '', '--ctx', '0')
    assert code == 1 and 'error' in e

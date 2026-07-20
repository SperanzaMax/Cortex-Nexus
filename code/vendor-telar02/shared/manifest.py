"""Run manifest (Handoff Section 9.2)."""
import json, hashlib, subprocess, os
from datetime import datetime


def _git_commit():
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', '--short', 'HEAD'],
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "nogit"


def _prereg_sha(path):
    try:
        with open(path, 'rb') as f:
            return hashlib.sha256(f.read()).hexdigest()
    except Exception:
        return "no-prereg"


def make(ws, config, seed, metrics=None, artifacts=None, prereg_path=None):
    ch = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]
    return dict(
        run_id=f"{ws}_s{seed}_{ch}", ws=ws, config=config, config_hash=ch,
        seed=seed, git_commit=_git_commit(),
        prereg_sha256=_prereg_sha(prereg_path) if prereg_path else "n/a",
        started=datetime.now().isoformat(), finished=datetime.now().isoformat(),
        chunks=1, metrics=metrics or {}, artifacts=artifacts or [], anomalies=[])


def save(manifest, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(manifest, f, indent=2)

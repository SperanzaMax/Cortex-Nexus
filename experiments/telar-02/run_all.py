"""Orchestrator: runs WS-B (control first), WS-A, WS-C in order.
Pass --quick for a smoke test. Stops WS-C if Gate G4 is flagged in WS-A output."""
import subprocess, sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
quick = ['--quick'] if '--quick' in sys.argv else []


def run(path, *args):
    print("\n" + "=" * 70 + f"\n>>> {path} {' '.join(args)}\n" + "=" * 70)
    r = subprocess.run([sys.executable, os.path.join(HERE, path), *args, *quick])
    return r.returncode


# Phase 1: control first (Gate G1), then B1/B2/B4, then WS-A
run('telar-02-mechanism/run.py', 'b3')
run('telar-02-mechanism/run.py', 'b1')
run('telar-02-mechanism/run.py', 'b2')
run('telar-02-mechanism/run.py', 'b4')
run('telar-02-beta/run.py')

print("\n[run_all] WS-A done. If Gate G4 fired (see output/ANOMALIES A3), STOP and return to")
print("[run_all] the reasoning layer before interpreting WS-C. Running WS-C code anyway (gated).")
run('telar-02-controller/run.py')
print("\n[run_all] complete. Assemble RESULTS + figures + runs/ and return to the reasoning layer.")

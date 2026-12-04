"""
Run the whole analysis in order (after downloading the data, see README.md).

    python run_all.py                  # everything (several hours: F and V steps are slow)
    python run_all.py --skip tutorial  # leave out a step
    python run_all.py --only ml        # run a single step

Each step is a separate script; results go to tables/ and figures to figs_*/.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = [  # (name, script, extra arguments, rough run time)
    ("tutorial", "fda_tutorial_replication.py", [], "a few minutes"),
    ("greenland", "fda_greenland.py", ["--data", "data"], "about 15 minutes"),
    ("final", "fda_final.py", ["--data", "data"], "about 1.5 hours"),
    ("ml", "ml_models.py", ["--data", "data"], "about 15 minutes"),
    ("verify", "verify_analysis.py", ["--data", "data"], "about 1 hour"),
    ("poster", "poster_figures.py", ["--data", "data"], "about 10 minutes"),
    ("presentation", "presentation_figures.py", [], "under a minute"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="run only these steps")
    ap.add_argument("--skip", nargs="*", default=[], help="skip these steps")
    a = ap.parse_args()
    data = HERE / "data"
    if not list(data.glob("*_day.csv")) or not (data / "c3s_greenland_sec.nc").exists():
        sys.exit("data/ is incomplete: run download_stations.py and download_satellite.py first")
    for name, script, extra, eta in STEPS:
        if (a.only and name not in a.only) or name in a.skip:
            continue
        print(f"\n=== {name}: {script} ({eta}) ===", flush=True)
        t0 = time.time()
        r = subprocess.run([sys.executable, script, *extra], cwd=HERE)
        if r.returncode != 0:
            sys.exit(f"{script} failed (exit code {r.returncode})")
        print(f"=== {name} done in {(time.time() - t0) / 60:.1f} min ===")


if __name__ == "__main__":
    main()

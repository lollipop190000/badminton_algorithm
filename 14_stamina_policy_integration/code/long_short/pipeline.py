"""Use a new output folder for each run. Keep training, fitting and evaluation separate."""

import os
from pathlib import Path
import subprocess
import sys


def main():
    d = Path(__file__).resolve().parent
    out = Path(sys.argv[1]).resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit("Choose an empty output folder.")
    env = dict(
        os.environ,
        STAMINA_OUT=str(out),
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONUTF8="1",
    )
    for stage in ["learn", "solve", "evaluate", "legacy", "robust", "summarize", "verify"]:
        subprocess.run([sys.executable, "-u", str(d / (stage + ".py"))], env=env, check=True)


if __name__ == "__main__":
    main()

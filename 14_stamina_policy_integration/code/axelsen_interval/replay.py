"""Run the interval-based Axelsen experiment after the Tmix2 baseline."""

from pathlib import Path
import argparse, hashlib, json, os, subprocess, sys


def run():
    src = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "workspace", type=Path, help="An external interval scratch directory"
    )
    args = parser.parse_args()
    path = args.workspace.resolve()
    if path.is_relative_to(src.parents[2]):
        raise SystemExit("Scratch path must be outside this checkout.")
    if not __debug__:
        raise SystemExit("Use Python with assertions enabled.")
    config = json.loads((src / "settings.json").read_text("utf8"))
    model = path / "cache" / "Tmix2.npy"
    if not model.exists():
        subprocess.run(
            [
                sys.executable,
                str(src.parent / "interval" / "pipeline.py"),
                str(path),
                "--models",
                "Tmix2",
                "--compare",
            ],
            check=True,
        )
    with model.open("rb") as fh:
        digest = hashlib.file_digest(fh, "sha256").hexdigest()
    if digest != config["generic_sha256"]:
        raise ValueError("Tmix2 SHA256 mismatch: check #45 reproduction environment.")
    if any(
        (path / key).exists()
        for key in [
            "value.npy",
            "checks.json",
            "ax.json",
            "mc_paths.csv.gz",
            "policy_eval.csv",
        ]
    ):
        raise SystemExit("Use a fresh interval run to keep prior results.")
    env = dict(
        os.environ,
        AXELSEN_OUT=str(path),
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONUTF8="1",
    )
    for entry in ("run_ax", "paths_ax", "compare", "checks_ax"):
        subprocess.run(
            [sys.executable, str(src / (entry + ".py"))], env=env, cwd=path, check=True
        )
    subprocess.run(
        [sys.executable, str(src / "verify.py"), str(path)],
        env=env,
        cwd=path,
        check=True,
    )


if __name__ == "__main__":
    run()

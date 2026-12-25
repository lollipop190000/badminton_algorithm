"""Reproduce the short-term stopping experiments outside the source tree."""

from pathlib import Path
import argparse, os, sys, subprocess, json, shutil

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run the complete grid, screens, Monte Carlo replicates and learned policies.",
    )
    parser.add_argument(
        "--learn", action="store_true", help="Also fit behavior cloning and CQL under Tmix2."
    )
    parser.add_argument(
        "--compare", action="store_true", help="Verify saved values against the committed run."
    )
    parser.add_argument("--models", nargs="+", default=["Tmix2"])
    args = parser.parse_args()
    root = args.output.resolve()
    if root.is_relative_to(HERE.parents[2]):
        raise SystemExit("Choose a scratch directory outside the repository.")
    root.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        INTERVAL_RUN=str(root),
        STAMINA_OUT=str(root / "reference"),
        OMP_NUM_THREADS="1",
        PYTHONUTF8="1",
    )

    def call(script, *extra):
        subprocess.run([sys.executable, str(HERE / (script + ".py")), *extra], check=True, env=env)

    config = json.loads((HERE / "models.json").read_text())
    names = list(config) if args.all else list(dict.fromkeys(["base"] + args.models))
    if args.learn and "Tmix2" not in names:
        names.append("Tmix2")
    if not set(names) <= set(config):
        raise SystemExit("Unknown model")
    call("reproduce", *names)
    call("sequence")
    if args.all:
        for script in ["screen", "refine", "routes", "dual"]:
            call(script)
        for group in [["base", "Tmix", "Gboth"], ["Tpoint"], ["Tpoint2", "Tmix2", "Gboth2"]]:
            call("stability", *group)
    if args.learn or args.all:
        learn = root / "interval-learning"
        (learn / "cache").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(
            root / "reference/cache/opponent_response.npz", learn / "cache/opponent_response.npz"
        )
        env["STAMINA_OUT"] = str(learn)
        call("train_interval")
        call("compare_methods")
    call("aggregate")
    if args.compare:
        call("verify", *names)


if __name__ == "__main__":
    main()

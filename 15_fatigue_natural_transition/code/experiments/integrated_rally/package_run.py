"""Publish a complete, verified integrated-rally run from local prediction staging."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil
import subprocess
from tempfile import TemporaryDirectory
import pandas as pd

from assess_rallies import digest
from legacy_kernel import INPUTS
from plot_rallies import draw
from rally_data import PROVENANCE, ROOT
from run_forecasts import F0, CALIBRATION, LEDGER
from serve_forecast import SPLITS

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[2] / "results/runs"


def record(path, anchor):
    return {"path":path.relative_to(anchor).as_posix(), "bytes":path.stat().st_size, "sha256":digest(path)}


def package(staging, output):
    staging, output = staging.resolve(), output.resolve()
    if output.exists() or output.parent != RUNS:
        raise ValueError("Choose an unused topic run ID")
    config = HERE / "PROTOCOL.md"
    code_rev = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    sources = [p for p in sorted(HERE.iterdir()) if p.suffix in (".py",".md")]
    if subprocess.check_output(["git","status","--porcelain","--",str(HERE)],cwd=ROOT):
        raise ValueError("Freeze all included research code before packaging")
    for split in ("validation","test","service_validation","service_test"):
        if not (staging/split/"metrics.csv").is_file():
            raise ValueError(f"Missing stage {split}")
    if not (staging/"validation/selection.json").is_file():
        raise ValueError("Missing validation selection lock")
    with TemporaryDirectory(dir=RUNS) as tmp:
        dest=Path(tmp)/output.name
        dest.mkdir()
        for split in ("validation","test","service_validation","service_test"):
            shutil.copytree(staging/split,dest/split)
            loss = pd.read_parquet(dest/split/"rally_losses.parquet",
                                   columns=["model","predicted_win_a","observed_win_a"])
            tie = loss.predicted_win_a.eq(.5)
            correct = loss.predicted_win_a.gt(.5).eq(loss.observed_win_a.astype(bool))
            loss.assign(tie=tie, credited_correct=correct.astype(float).where(~tie,.5)).groupby("model").agg(
                rallies=("tie","size"), tied_forecasts=("tie","sum"), credited_correct=("credited_correct","sum"),
                winner_accuracy=("credited_correct","mean")).to_csv(dest/split/"winner_accuracy.csv")
        for name in ("fit.json","bank.parquet","bank_predictions.parquet","validation_predictions.parquet",
                     "test_predictions.parquet","commands.txt"):
            shutil.copy2(staging/name,dest/name)
        for p in sorted(staging.glob("*_predictions.json")):
            shutil.copy2(p,dest/p.name)
        for name in ("validation_trace.parquet","test_trace.parquet","bank_trace.parquet"):
            shutil.copy2(staging/name,dest/name)
        draw(dest)
        files=sorted(p for p in dest.rglob("*") if p.is_file())
        for p in files:
            if p.stat().st_size > 95_000_000:
                raise ValueError(f"Research output requires a lossless partition: {p}")
        inputs=sorted(set([*PROVENANCE,*INPUTS,F0,CALIBRATION,LEDGER/"ledger_totals.parquet",
                           *(SPLITS/f"{split}.csv" for split in ("train","validation","test"))]))
        training = json.loads((dest/"fit.json").read_text(encoding="utf-8"))
        run={
            "schema_version":1, "run_id":dest.name, "status":"completed", "code_commit":training["code_commit"],
            "packaging_commit":code_rev,
            "command":(dest/"commands.txt").read_text(encoding="utf-8-sig").strip(),
            "seed":20261202, "environment":{"python":platform.python_version(),"platform":platform.platform(),
                  "packages":{k:version(k) for k in ("numpy","pandas","scipy","pyarrow","matplotlib")}},
            "config":record(config,ROOT),"inputs":[record(p,ROOT) for p in inputs],
            "sources":[record(p,ROOT) for p in sources], "outputs":[record(p,dest) for p in files],
            "split":"Official match-level Shuttle split. Train fit, validation selection lock, reused historical test.",
            "metrics":"Real rally winner Brier, discrete length CRPS and observed first-step shot, zone and movement errors.",
            "limitations":["Previously used validation and test matches. Repeated players are permitted across splits.",
                           "Serve-time early contacts use empirical training openings. Feedback diverges in later strokes.",
                           "Model-defined physical workloads; the data do not measure individual metabolic reserves.",
                           "The archived hard-budget behavior uses rather different learned action and transition probabilities. "
                           "The same-kernel hard and no-state comparisons isolate the contributions of those choices."],
        }
        (dest/"RUN.json").write_text(json.dumps(run,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        dest.rename(output)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("staging",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    package(args.staging,args.output)

"""Select on development outcomes, lock the choice, then score all frozen forecasts."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import numpy as np

from mechanisms import CANDIDATES, NATURAL, PAIRED
from rally_data import SHOT_NAMES, targets
from rally_diagnostics import supplementary
from rally_scores import KEY, length_scores, metrics, paired, score, select_candidate
from serve_forecast import forecast_at_service, service_starts, service_truth

HARD = ["hard_M0_P50", "hard_M3_P50"]
REFERENCES = [*HARD, NATURAL]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def conditioned(pred, truth):
    intact = pred.merge(truth[KEY], on=KEY, validate="many_to_one")
    if not len(intact):
        raise ValueError("No intact matched predictions")
    return intact, truth.merge(pred[KEY].drop_duplicates(), on=KEY, validate="one_to_one")


def sampling_audit(pred, truth):
    aligned = pred.merge(truth[[*KEY,"actual_win_a","remaining"]],on=KEY,validate="many_to_one")
    rows = []
    for name, group in aligned.groupby("model",sort=False):
        y = group.actual_win_a.to_numpy(dtype=float)
        nll = np.square(group.p_a_win - y)
        row = {"model":name,"mean_brier":nll.mean(),
               "mc_bias_corrected_brier":(nll - group.mc_se_a_win**2).mean(),
               "replicas":int(group.replicas.min()),"unresolved":int(group.unresolved.sum()),
               "simulated_trajectories":int(group.replicas.sum()),
               "generated_contacts":int(group.n_generated_hits.sum()),
               "initial_hard_fraction":group.initial_hard_mass.mean(),
               "simultaneous_exhaustion_fraction":group.p_yes_tie.mean(),
               "natural_end_fraction":group.natural_termination_mass.mean()}
        absolute = [np.asarray(m) @ np.abs(np.arange(len(m))-n)
                    for m,n in zip(group.remaining_pmf, group.remaining)]
        row["mc_bias_corrected_crps"] = np.mean(absolute - group.length_fair_pair_penalty.to_numpy())
        for half in (0,1):
            row[f"half{half}_brier"] = np.square(group[f"p_a_win_{half}"] - y).mean()
            row[f"half{half}_crps"] = np.mean([length_scores(p,n)[0]
                    for p,n in zip(group[f"remaining_pmf_{half}"], group.remaining)])
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_stage(split, file, output, lock=None, expected_lock=None):
    if output.exists():
        raise FileExistsError(output)
    if split == "test":
        if lock is None or digest(lock) != expected_lock:
            raise ValueError("Test scoring requires the locked development selection and its digest")
        selected = json.loads(lock.read_text(encoding="utf-8"))["selected"]
    predictions = pd.read_parquet(file)
    truth = targets(split, entries=predictions[KEY].drop_duplicates().assign(entry_id=lambda f: f.rally_id))
    truth["first_shot"] = truth.first_shot.map({name: i for i, name in enumerate(SHOT_NAMES)})
    truth["first_zone"] = truth.first_zone.where(truth.first_zone.between(1, 16)) - 1
    pred, truth = conditioned(predictions, truth)
    losses = score(pred, truth)
    m = metrics(losses)
    if split == "validation":
        selected = select_candidate(m, CANDIDATES)
    archival = ["archived_" + name for name in HARD if "archived_" + name in set(m.model)]
    pairs = paired(losses, CANDIDATES, [*REFERENCES, *archival])
    for candidate in CANDIDATES:
        twin = PAIRED[candidate]
        if twin in set(m.model):
            pairs = pd.concat([pairs, paired(losses, [candidate], [twin])], ignore_index=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / output.name
        stage.mkdir()
        m.to_csv(stage / "metrics.csv", index=False)
        pd.DataFrame([{"forecast_origins": len(predictions[KEY].drop_duplicates()),
                       "scored_intact_rallies": len(truth), "matches": truth.match_id.nunique(),
                       "forecast_models": m.model.nunique()}]).to_csv(stage/"enrollment.csv", index=False)
        pairs.to_csv(stage / "paired.csv", index=False)
        sampling_audit(pred, truth).to_csv(stage / "simulation_audit.csv",index=False)
        supplementary(split, pred, truth, losses, stage)
        truth.to_parquet(stage / "truth.parquet", index=False)
        losses.to_parquet(stage / "rally_losses.parquet", index=False, compression="zstd")
        losses.groupby(["model", "match_id"]).agg(rallies=("brier", "size"), brier=("brier", "mean"),
                crps=("length_crps", "mean")).to_csv(stage / "per_match.csv")
        if split == "validation":
            record = {"selected": selected, "criterion": "winner Brier, then length CRPS, then candidate ID",
                      "scope": "fourth contact on development matches", "forecasts_sha256": digest(file),
                      "validation_metrics_sha256": digest(stage / "metrics.csv"), "candidates": list(CANDIDATES)}
            (stage / "selection.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    print(split, selected, m[["model", "brier", "length_crps"]].to_string(index=False))


def evaluate_service(bank_file, forecast_file, split, out):
    if out.exists():
        raise FileExistsError(out)
    starts = service_starts(split)
    train = service_starts("train").merge(service_truth("train"), on=KEY, validate="one_to_one")
    bank = pd.read_parquet(bank_file)
    bank_pred = pd.read_parquet(forecast_file)
    predictions = forecast_at_service(bank, bank_pred, starts, train)
    pred, truth = conditioned(predictions, service_truth(split))
    losses = score(pred, truth)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / out.name
        stage.mkdir()
        metrics(losses).to_csv(stage / "metrics.csv", index=False)
        pd.DataFrame([{"service_starts":len(starts), "scored_intact_rallies":len(truth),
                       "ending_by_third_contact":int(truth.remaining.le(3).sum()),
                       "matches":truth.match_id.nunique(), "training_bank":len(bank)}]).to_csv(
            stage/"enrollment.csv", index=False)
        archived = ["archived_" + name for name in HARD if "archived_" + name in set(losses.model)]
        paired(losses, CANDIDATES, [*REFERENCES, *archived]).to_csv(stage / "paired.csv", index=False)
        # The service-time distributions are constant for the same known server and A/B slot.
        # Store them once per server/role/model and retain a loss row for each scored rally.
        distributions = pred.merge(starts, on=KEY, validate="many_to_one")
        distributions = distributions.drop(columns=KEY).drop_duplicates(subset=["model", "server", "server_a"])
        distributions.to_parquet(stage / "predictive_distributions.parquet", index=False, compression="zstd")
        starts.to_parquet(stage / "service_starts.parquet", index=False, compression="zstd")
        losses.to_parquet(stage / "rally_losses.parquet", index=False, compression="zstd")
        stage.rename(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=["validation", "test"])
    cli.add_argument("--predictions", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--lock", type=Path)
    cli.add_argument("--lock-sha256")
    cli.add_argument("--service-bank", type=Path)
    args = cli.parse_args()
    if args.service_bank:
        if args.split == "test" and (args.lock is None or digest(args.lock) != args.lock_sha256):
            cli.error("Test scoring requires the development lock")
        evaluate_service(args.service_bank, args.predictions, args.split, args.output)
    else:
        evaluate_stage(args.split, args.predictions, args.output, args.lock, args.lock_sha256)

"""Combine verified trial, test-match, and numerical results for the two-cost study."""
import argparse
import hashlib
from importlib.metadata import version
import json
import platform
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from src.ledger import source_files
from src.stamina_environment import FROZEN_DATASETS, REFIT, REPO
from src.strength_rollout import ARCHIVES, MODELS
from src.strength_rollout_assets import CONFIGS, REFERENCE_RELEASE, REFERENCE_RUN, prior_source


def file_record(path, base):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(path=path.relative_to(base).as_posix(), bytes=path.stat().st_size, sha256=digest)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")


def numerical_table(run, prior, tolerances):
    rows = []
    for model in MODELS:
        for strength, policy in CONFIGS[1:]:
            source = prior if prior_source(model, strength, policy) else run/model/strength
            files = sorted((source / "numerical").glob(policy+"_p*_p*.json"))
            conditions = set()
            for f in files:
                info = json.loads(f.read_bytes())
                final = info["attempts"][-1]
                diagnostics = [final["sampled_residual"], final["solver_residual"], final["max_query_change"]]
                if (len(info["attempts"]) < 2 or len(info["cases"]) != 2 or not np.isfinite(diagnostics).all()
                        or max(final["sampled_residual"], final["solver_residual"]) > tolerances["sampled_residual"]
                        or final["max_query_change"] > tolerances["refinement"] or len(final["sha256"]) != 64):
                    raise ValueError(f"Invalid numerical calibration: {f}")
                for case in info["cases"]:
                    if (case["condition"] in conditions or case["samples"] != 20000 or not np.isfinite(case["error"])
                            or abs(case["error"]) > tolerances["exact_cost_mc_mean_error"]):
                        raise ValueError(f"Incomplete or duplicate case: {f}")
                    conditions.add(case["condition"])
                    rows.append(dict(model=model, strength=strength, policy=policy, **case,
                                     focal_quantile=info["focal_budget_quantile"], other_quantile=info["other_budget_quantile"],
                                     residual=final["sampled_residual"], refinement=final["max_query_change"],
                                     grid_bytes=final["grid_bytes"], grid_sha256=final["sha256"],
                                     reused=source == prior))
            if len(files) != 16 or conditions != set(range(32)):
                raise ValueError(f"Incomplete {model}/{strength}/{policy} grids")
    return pd.DataFrame(rows)


def public_catalog(run, prior, tag):
    rows = []
    for model in MODELS:
        for strength, policy in CONFIGS:
            rec = json.loads((run / f"raw_assets/{model}-{strength}-{policy}.json").read_bytes())
            reused = prior_source(model, strength, policy)
            if reused:
                original = json.loads((prior / f"raw_assets/{policy}.json").read_bytes())
                if original["sha256"] != rec["sha256"]:
                    raise ValueError("Reused public archive checksum changed")
            tag_name = REFERENCE_RELEASE if reused else tag
            rally_count = sum(v["rows"] for k,v in rec["members"].items() if k.endswith("/rallies.parquet"))
            hit_count = sum(v["rows"] for k,v in rec["members"].items() if k.endswith("/hits.parquet"))
            if rally_count != 640000 or len(rec["members"]) != 64 or hit_count < rally_count:
                raise ValueError(f"Incomplete raw archive {rec['filename']}")
            rows.append(dict(model=model, strength=strength, policy=policy, reused=reused, rallies=rally_count,
                             strokes=hit_count, filename=rec["filename"], public_tag=tag_name,
                             url=(f"https://github.com/lollipop190000/badminton_algorithm/releases/download/{tag_name}/{rec['filename']}"
                                  if tag_name else ""),
                             bytes=rec["bytes"], sha256=rec["sha256"]))
    return pd.DataFrame(rows)


def figure(rows, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig, axes = plt.subplots(2, 3, figsize=(11.8,6.4), constrained_layout=True)
    metrics = [("rate", "Test shot agreement"), ("payoff", "Simulated mean reward"),
               ("natural_conditional_win", "Wins among shot-ended rallies")]
    for i, model in enumerate(MODELS):
        group = rows.loc[rows.model == model]
        base = group.loc[group.policy == "baseline"].iloc[0]
        for j, (metric, title) in enumerate(metrics):
            ax = axes[i,j]
            ax.axhline(base[metric], color="#666666", linestyle=":", label="Original Bellman")
            for policy, label, color, marker in [("zone","Receiving zone","#9a571a","s"),
                                                  ("incoming","Zone and incoming shot","#126984","o")]:
                series = group.loc[group.policy == policy].set_index("strength").loc[["low","middle","high"]]
                ax.plot(range(3), series[metric], color=color, marker=marker, label=label)
                if metric == "rate":
                    ax.fill_between(range(3),series.low,series.high,color=color,alpha=.1)
            ax.set_xticks(range(3), ["0.5×","1×","2×"])
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            ax.grid(axis="y",alpha=.2)
            if i == 0:
                ax.set_title(title)
            if j == 0:
                ax.set_ylabel(model[:2])
    axes[1,1].set_xlabel("Penalty relative to the validation-derived midpoint")
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncols=3,frameon=False)
    fig.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(fig)


def finalize(repo, run, source_commit=None):
    topic = repo/"14_stamina_policy_integration"
    prior = topic/"results/runs"/REFERENCE_RUN
    protocol = json.loads((run/"protocol.json").read_bytes())
    effective = json.loads((run/"calibration/strengths.json").read_bytes())
    zero = json.loads((run/"M3_v2/lambda_zero_audit.json").read_bytes())
    if (zero["compared_grid_values"] != 943718400 or zero["max_absolute_grid_difference"] != 0
            or zero["max_independent_residual"] > protocol["numerical_tolerances"]["sampled_residual"]
            or sorted(c["parity"] for c in zero["policy_comparisons"]) != [0,1]
            or any(c["changed_actions"] != 0 or c["boundary_modified_supported_scores"] == 0 or
                   c["max_supported_action_score_difference"] > 1e-12 for c in zero["policy_comparisons"])):
        raise ValueError("M3 zero-penalty equivalence check failed")
    replay = pd.read_csv(run/"strength_m3_baseline_reproduction.csv")
    if (sorted(replay.condition) != list(range(32)) or not replay.trials.eq(20000).all()
            or not replay.different_action_counts.eq(0).all() or not replay.max_absolute_aggregate_discrepancy.eq(0).all()):
        raise ValueError("M3 baseline differs from the paper's 32 archived conditions")
    expected = {s: protocol["calibrated_middle"] * f for s,f in protocol["multipliers"].items()}
    if effective["lambda_by_level"] != expected:
        raise ValueError("Computed and prespecified strength schedules differ")
    checks = numerical_table(run, prior, protocol["numerical_tolerances"])
    catalogs = public_catalog(run, prior, protocol.get("public_raw_release"))
    sim = pd.read_csv(run/"strength_rollout_summary.csv")
    log = pd.read_csv(run/"strength_logged_rates.csv")
    test = log.query("split == 'test' and cohort == 'p50_p50' and incoming == 'all' and response == 'match' and policy != 'observed'")
    keys = ["model","strength","policy"]
    t = sim.merge(test[keys+["unique_receipts","weighted_numerator","rate","low","high"]],
                  on=keys, validate="one_to_one", how="inner")
    if len(t) != 14 or set(map(tuple,t[keys].to_numpy())) != {(m,s,p) for m in MODELS for s,p in CONFIGS}:
        raise ValueError("Missing or unexpected strategy comparisons")
    t = t.merge(catalogs[keys+["rallies","strokes"]], on=[*keys,"rallies","strokes"],validate="one_to_one")
    if len(t) != 14 or t.rallies.sum()!=8960000:
        raise ValueError("Raw row counts disagree with the summaries")
    reasons = ["natural_win","natural_loss","self_exhaustion","opponent_exhaustion","both_exhaustion"]
    for left, right in [(t[reasons].sum(axis=1),1.), (t.payoff,t.natural_win+t.opponent_exhaustion+.5*t.both_exhaustion),
                        (t.natural_conditional_win,t.natural_wins/t.natural_ends)]:
        np.testing.assert_allclose(left,right,atol=1e-12,rtol=0.)
    t["penalty_strength"] = t.strength.map(dict(baseline=0.,**expected))
    t = t.sort_values(["model","penalty_strength","policy"])
    t.to_csv(run/"strategy_comparison.csv",index=False)
    catalogs.to_csv(run/"release_assets.csv",index=False)
    checks.to_csv(run/"numerical_validation.csv",index=False)
    figure(t,run/"response_strengths.png")
    sources = set()
    for model in MODELS:
        sources.update(source_files(repo,model).values())
        costs = repo/".runtime/outputs/budget_cql/runs"/FROZEN_DATASETS[model]
        sources.update(costs/f for f in ("costs.npz","common_mask.npy","dataset_contract.json"))
        for rid in ARCHIVES[model]:
            root = topic/"results/runs"/rid
            sources.update([root/"RUN.json",root/"config.json"])
            for grid_run in json.loads((root/"config.json").read_bytes())["bellman_run"]:
                sources.update(topic/"results/runs"/grid_run/f for f in ("stamina_bellman_grid_artifacts.json","stamina_bellman_validation.csv"))
    refit = repo/REFIT.relative_to(REPO)
    sources.update([prior/"RUN.json", prior/"logged_predictions.parquet", prior/"calibration/penalties.npz",
                    prior/"m0-baseline-rebuild.json",refit/"RUN.json", refit/"coefficients.csv",
                    repo/".runtime/outputs/fatigue_terminal/baseline_train.npz"])
    sources.add(repo/"05_energy_budget/code/src/energy_strategy.py")
    published = topic/"results/runs/20261209-response-strengths-v1"
    if run.name != published.name:
        sources.update([published/"protocol.json",published/"m3-baseline-sidecars.json",published/"RUN.json"])
    for policy in ("baseline","zone","incoming"):
        sources.add(prior/f"raw_assets/{policy}.json")
    source_commit = source_commit or subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
    program = sorted([*(topic/"code/src").glob("strength_*.py"),*(topic/"code/src").glob("incoming_*.py")])
    outputs = [file_record(p,run) for p in sorted(run.rglob("*")) if p.is_file() and
               p.name != "RUN.json" and "logged" not in p.relative_to(run).parts]
    environment = {name: version(name) for name in ("numpy","pandas","numba","scipy","pyarrow","matplotlib")}
    environment.update(python=platform.python_version(),platform=platform.platform())
    write_json(run/"RUN.json",dict(schema_version=1,run_id=run.name,status="completed",code_commit=source_commit,
        command="python run.py exec -m src.strength_study --run-id NEW_RUN_ID --work-dir ABSOLUTE_WORK_DIR --prior-assets ABSOLUTE_PRIOR_ZIP_DIR",
        seed=20261125,environment=environment,config=file_record(run/"protocol.json",run),
        split="62 training, 14 validation, 15 test matches; model-specific budgets, simulation starts from the archived training openings.",
        inputs=[file_record(p,repo) for p in sorted(sources)],executed_sources=[file_record(p,repo) for p in program],
        metrics=dict(configurations=len(t),trials=int(t.rallies.sum()),new_trials=int(catalogs.loc[~catalogs.reused,"rallies"].sum()),
                     strokes=int(t.strokes.sum()),checks=len(checks),worst_independent_residual=float(checks.residual.max()),
                     max_refinement=float(checks.refinement.max()),max_mc_discrepancy=float(checks.error.abs().max())),
        outputs=outputs,limitations=["CQL figures are historical fixed references with original information.",
            "Paired simulation intervals condition on the fitted environment. Shot agreement is measured on observational data.",
            "Prespecified strength contrasts use pointwise uncertainty; no final policy was chosen on test performance."]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--source-commit")
    args=p.parse_args()
    finalize(args.repo.resolve(),args.run.resolve(),args.source_commit)

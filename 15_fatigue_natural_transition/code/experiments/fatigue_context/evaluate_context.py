"""Separate tactical context and past workload on matched historical Shuttle contacts."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
for module in (HERE.parent, HERE.parent / "fatigue_reserve", HERE.parent / "stroke_mechanics"):
    sys.path.insert(0, str(module))

from contact_offset.historical_anchor import ARCHIVE, crossfit_original_f0  # noqa: E402
import evaluate_reserve as history  # noqa: E402
import mechanics_data as mechanics  # noqa: E402
import mechanics_features as tactical  # noqa: E402
import reserve_data as data  # noqa: E402
import reserve_features as reserve  # noqa: E402

common, shared, offset = history.common, history.shared, history.offset
TOPIC, ROOT = history.TOPIC, history.ROOT
RUNS = TOPIC / "results/runs"
R5_ARCHIVE = RUNS / "20261202-stroke-mechanics-shuttle"
R5_SELECTION = RUNS / "20261202-stroke-mechanics-comparison/selection_frozen.json"
R5_MODEL = "integrated_exchange"
DEFAULT_OUTPUT = RUNS / "20261202-fatigue-context-factorial"
ARMS = ("context", "tactics", "dose", "tactics_dose")
CHANNELS = ("portable", "portable_matched_measured", "measured")
EXPECTED_MATCHES = {"train": 62, "validation": 14, "test": 15}


def arm_features(context, tactics, dose):
    if not (context.index.equals(tactics.index) and context.index.equals(dose.index)):
        raise ValueError("Factorial components describe different contacts")
    if tuple(dose.columns) != reserve.HISTORY_COLUMNS:
        raise ValueError("Each fatigue arm needs the two registered role dose terms")
    full = pd.concat([context, tactics, dose], axis=1)
    if not full.columns.is_unique or not np.isfinite(full.to_numpy(dtype=float)).all():
        raise ValueError("The four arms require unique finite context, tactic and dose fields")
    return {
        "context": context,
        "tactics": full.drop(columns=list(dose)),
        "dose": full.drop(columns=list(tactics)),
        "tactics_dose": full,
    }


def role_columns(features):
    actor = tuple(c for c in features if not c.startswith("receiver_"))
    receiver = tuple(c for c in features if not c.startswith("actor_"))
    return actor, receiver


def encode_base(base, columns=None):
    categories = [column for column in base if not pd.api.types.is_numeric_dtype(base[column])]
    coded = pd.get_dummies(base, columns=categories, dtype=float)
    return coded if columns is None else coded.reindex(columns=columns, fill_value=0.)


def interaction_losses(losses, metric):
    return (losses["tactics_dose"][metric] - losses["tactics"][metric]
            - losses["dose"][metric] + losses["context"][metric])


class MeasuredTransformer(reserve.FeatureTransformer):
    """Use observed contact-to-contact displacement with the same R6 work formula."""

    def __init__(self, reference, positions):
        super().__init__(reference.shot_levels, reference.table)
        self.positions = positions.loc[:, list(data.POSITION_COLUMNS)]

    def _portable_distances(self, sequence, contacts, crossfit):
        positions = self.positions.loc[sequence.index].to_numpy(dtype=float).reshape(-1, 2, 2)
        distance = np.linalg.norm(positions - reserve._prior(positions), axis=2)
        return np.where(sequence.live[:, None], distance, 0.)


def align_tactics(strokes, split):
    source = mechanics.load_shuttle_mechanics(split)
    x = source.loc[:, list(tactical.PREDICTOR_COLUMNS)]
    transformer = tactical.fit_features(x)
    blocks = transformer.transform(x, models=(tactical.CONTROL, R5_MODEL))
    keys = pd.MultiIndex.from_frame(source[data.KEY])
    all_keys = pd.MultiIndex.from_frame(strokes[data.KEY])
    allowed = offset.zone_features.valid_feature_rows(x).set_axis(keys).reindex(all_keys, fill_value=False)
    aligned = {name: frame.set_axis(keys).reindex(all_keys).set_axis(strokes.index)
               for name, frame in blocks.items()}
    availability = aligned[tactical.CONTROL]
    full = aligned[R5_MODEL]
    if not availability.equals(full.loc[:, availability.columns]):
        raise ValueError("R5 availability covariates differ from the integrated tactical model")
    return allowed.set_axis(strokes.index), availability, full.drop(columns=list(availability)), shared.input_records(source)


def prepare(split):
    raw = data.load_shuttle_reserve(split_names=(split,))
    if raw.match_id.nunique() != EXPECTED_MATCHES[split]:
        raise ValueError(f"The registered Shuttle {split} match count changed")
    tactical_valid, availability, tactics, inputs = align_tactics(raw, split)
    portable = raw.loc[:, list(reserve.PREDICTOR_COLUMNS)]
    measured = portable.copy()
    positions = raw.loc[:, list(data.POSITION_COLUMNS)]
    measured["history_valid"] &= np.isfinite(positions).all(axis=1)
    return {
        "rows": raw, "portable": portable, "measured": measured, "positions": positions,
        "tactical_valid": tactical_valid, "availability": availability, "tactics": tactics,
        "inputs": [*shared.input_records(raw), *inputs],
    }


def package_cohort(prepared, split, channel, feature_lookup, selected, *, training=False, base_columns=None):
    raw = prepared["rows"]
    predictor = prepared["portable" if channel == "portable" else "measured"]
    mask = prepared["tactical_valid"] & reserve.valid_feature_rows(predictor)
    cohort = f"shuttle_{split}:{channel}"
    rows, coverage = common.cohort(raw, mask, cohort)
    transformer = MeasuredTransformer(feature_lookup, prepared["positions"]) if channel == "measured" else feature_lookup
    ablation = reserve.ABLATIONS[selected]
    names = (reserve.INSTANT_CONTROL, ablation, selected)
    blocks = transformer.transform(predictor, models=names, crossfit=training and channel != "measured")
    current = encode_base(blocks[reserve.INSTANT_CONTROL].loc[rows.index], base_columns)
    no_dose = blocks[ablation].loc[rows.index]
    full = blocks[selected].loc[rows.index]
    history.check_no_dose(full, no_dose, reserve.HISTORY_COLUMNS)
    context = pd.concat([current, no_dose, prepared["availability"].loc[rows.index]], axis=1)
    tactics = prepared["tactics"].loc[rows.index]
    features = arm_features(context, tactics, full.loc[:, list(reserve.HISTORY_COLUMNS)])
    return cohort, rows, coverage, features, current.columns.tolist()


def fit_arms(features, rows, anchor):
    fitted = {}
    with threadpool_limits(limits=1):
        for arm, frame in features.items():
            actor, receiver = role_columns(frame)
            fitted[arm] = history.fit_history(
                frame, rows.event.to_numpy(), anchor, actor, receiver, nonnegative=reserve.HISTORY_COLUMNS,
            )
    return fitted


def archived_tactical(rows, anchor):
    name = f"refit_{R5_MODEL}"
    probability = [f"{name}_{label}" for label in "LWC"]
    original = [f"F0_{label}" for label in "LWC"]
    saved = pd.read_parquet(R5_ARCHIVE / "predictions.parquet", columns=[*data.KEY, "event", *original, *probability])
    keys = rows[data.KEY + ["event"]].merge(saved, on=data.KEY, validate="one_to_one", how="left",
                                           suffixes=("_current", "_archive"))
    if keys[probability].isna().any(axis=None) or not keys.event_current.eq(keys.event_archive).all():
        raise ValueError("The matched historical test does not have identical original R5 score rows")
    np.testing.assert_allclose(keys[original], anchor, atol=0, rtol=0)
    return keys[probability].to_numpy(dtype=float)


def score(cohort, rows, fits, features, *, with_r5):
    reference = common.archived_probabilities(rows)["F0"]
    probabilities = {"F0": reference,
                     **{arm: history.predict_history(fits[arm], features[arm], reference) for arm in ARMS}}
    if with_r5:
        probabilities["archive_r5_refit"] = archived_tactical(rows, reference)
    tables, losses, predictions = history.summarize(cohort, rows, probabilities)
    pairs = [
        ("tactics", "context"), ("dose", "context"), ("tactics_dose", "tactics"),
        ("tactics_dose", "dose"), ("tactics_dose", "context"),
        *((arm, "F0") for arm in ARMS),
    ]
    if with_r5:
        pairs += [("archive_r5_refit", "F0"), ("tactics_dose", "archive_r5_refit")]
    intervals, matches = history.evaluate_pairs(cohort, rows, losses, pairs)
    references = {row["model"]: row["nll"] for row in tables["metrics"]}
    for result in intervals:
        if result["metric"] == "nll":
            result.update(history.effect_gate(result, references[result["reference"]], relative_minimum=.02))
    interactions = []
    for metric in ("nll", "brier"):
        result, _ = shared.match_comparison(interaction_losses(losses, metric), rows.match_id, exact=True)
        interactions.append({"cohort": cohort, "metric": metric, **result})
    tables.update(paired_intervals=intervals, paired_matches=matches, interaction=interactions)
    return tables, predictions, probabilities


def source_version():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != ROOT:
        raise ValueError("Expected the independent research repository")
    experiment = common.text_path(HERE)
    inherited = (
        "contact_offset/historical_anchor.py", "contact_offset/evaluate_offset.py",
        "contact_zone/evaluate_contact_zone.py", "contact_zone/fine_data.py", "contact_zone/zone_features.py",
        "fatigue_reserve/evaluate_reserve.py", "fatigue_reserve/reserve_data.py", "fatigue_reserve/reserve_features.py",
        "movement_end/data.py", "movement_end/evaluate.py", "portable_end/evaluate_portable.py",
        "portable_end/portable_features.py", "stroke_mechanics/mechanics_data.py", "stroke_mechanics/mechanics_features.py",
    )
    depends = [common.text_path(HERE.parent / relative) for relative in inherited]
    depends.append(common.text_path(TOPIC / "code/src/natural_transition.py"))
    required = {f"{experiment}/{name}" for name in ("PROTOCOL.md", "evaluate_context.py", "test_evaluate_context.py")}
    tracked = git("ls-files", "--", experiment, *depends).splitlines()
    if not (required | set(depends)).issubset(tracked) or git(
        "status", "--porcelain", "--untracked-files=all", "--", experiment, *depends
    ):
        raise ValueError("Commit the contextual comparison protocol and implementation before scoring")
    return git("rev-parse", "HEAD"), [common.file_record(ROOT / filename) for filename in tracked]


def selection_state(path, digest):
    if common.file_digest(path) != digest:
        raise ValueError("The R6 registered selection hash does not match")
    state = json.loads(path.read_text(encoding="utf-8"))
    selected = state.get("selected")
    if selected not in reserve.CANDIDATES or state["ablation"] != reserve.ABLATIONS[selected]:
        raise ValueError("The R6 selection lacks the registered dose and exact no-dose pair")
    if state["history_columns"] != list(reserve.HISTORY_COLUMNS):
        raise ValueError("The selected R6 role terms disagree with the registered implementation")
    archived = json.loads((R5_ARCHIVE / "RUN.json").read_text(encoding="utf-8"))
    frozen_r5 = json.loads(R5_SELECTION.read_text(encoding="utf-8"))
    if archived["selection_sha256"] != common.file_digest(R5_SELECTION) or frozen_r5["selected"] != R5_MODEL:
        raise ValueError("Historical Shuttle tactics must use the original R5 Shuttle adaptation")
    return selected, state


def extend_tables(target, new):
    for name, records in new.items():
        target.setdefault(name, []).extend(records)


def run(selection, digest, out):
    if out.exists():
        raise FileExistsError(f"Choose an unused historical factorial output directory: {out}")
    head, sources = source_version()
    selected, frozen = selection_state(selection, digest)
    prepared = prepare("train")
    train = prepared["rows"]
    groups = train.match_id
    _, folds = offset.assign_folds(groups)
    fold_by_match = {record["group_id"]: record["anchor_fold"] for record in folds}
    lookup = reserve.fit_features(train.loc[:, list(reserve.TRAINING_COLUMNS)], groups=groups, group_folds=fold_by_match)
    if lookup.to_state() != frozen["feature_transform"]:
        raise ValueError("R6's original feature dictionary could not be reconstructed")
    coverage, coefficients, training_brackets = [], {}, {}
    any_train = pd.Series(False, index=train.index)
    train_packages = {}
    for channel in CHANNELS:
        cohort, rows, denominator, blocks, columns = package_cohort(
            prepared, "train", channel, lookup, selected, training=True,
        )
        train_packages[channel] = (rows, blocks, columns)
        coverage.extend(denominator)
        any_train.loc[rows.index] = True
    if not train_packages["portable_matched_measured"][0].index.equals(train_packages["measured"][0].index):
        raise ValueError("Measured and lookup work differ in scored training contact support")
    anchor, reconstruction = crossfit_original_f0(train.loc[any_train], fold_by_match)
    anchor = pd.DataFrame(anchor, index=train.index[any_train])
    for channel, (rows, blocks, columns) in train_packages.items():
        fits = fit_arms(blocks, rows, anchor.loc[rows.index].to_numpy())
        coefficients[channel] = {"base_columns": columns, "fits": fits}
        training_brackets[channel] = {
            column: np.quantile(blocks["tactics_dose"][column], [.1, .9]).tolist()
            for column in reserve.HISTORY_COLUMNS
        }
    inputs = [*prepared["inputs"], common.file_record(selection), common.file_record(R5_SELECTION),
              common.file_record(ARCHIVE / "selection_frozen.json"), common.file_record(R5_ARCHIVE / "RUN.json"),
              common.file_record(R5_ARCHIVE / "predictions.parquet")]
    del train_packages, prepared, anchor

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fatigue-context-", dir=out.parent) as temporary:
        stage = Path(temporary) / out.name
        stage.mkdir()
        common.write_json(stage / "coefficients.json", {
            "dose_variant": selected, "reserve_selection_sha256": digest, "models": coefficients,
            "training_brackets": training_brackets, "feature_transform": lookup.to_state(),
            "code_commit": head, "reference_event_order": list(common.EVENTS),
        })
        tables, predictions = {}, []
        # Only after all four-arm coefficients are fixed is the reused score cohort loaded.
        for split in ("validation", "test"):
            prepared = prepare(split)
            if set(groups) & set(prepared["rows"].match_id):
                raise ValueError("A historical comparison match entered the fitted coefficients")
            inputs.extend(prepared["inputs"])
            measured_index = None
            for channel, model in coefficients.items():
                cohort, rows, denominator, blocks, _ = package_cohort(
                    prepared, split, channel, lookup, selected, base_columns=model["base_columns"],
                )
                if channel == "portable_matched_measured":
                    measured_index = rows.index
                if channel == "measured" and not measured_index.equals(rows.index):
                    raise ValueError("Measured and lookup fatigue disagree on historical contact support")
                metrics, pred, probabilities = score(cohort, rows, model["fits"], blocks, with_r5=split == "test")
                metrics["dose_support"] = history.dose_support(
                    cohort, rows, blocks["tactics_dose"], model["fits"]["tactics_dose"], reserve.HISTORY_COLUMNS,
                )["roles"]
                metrics["dose_dashboard"] = history.dose_dashboard(
                    cohort, rows, blocks["tactics_dose"], training_brackets[channel], model["fits"]["tactics_dose"],
                    probabilities["tactics_dose"], probabilities["tactics"],
                )
                extend_tables(tables, metrics)
                coverage.extend(denominator)
                predictions.append(pred)
        tables.update(coverage=coverage, training_folds=folds)
        for name, records in tables.items():
            common.save_csv(stage / f"{name}.csv", records)
        pd.concat(predictions, ignore_index=True).to_parquet(stage / "predictions.parquet",
                                                            index=False, compression="zstd")
        common.write_json(stage / "RUN.json", {
            "run_id": out.name, "schema_version": 1, "status": "completed", "code_commit": head,
            "config": common.file_record(HERE / "PROTOCOL.md"), "dose_variant": selected,
            "reserve_selection_sha256": digest, "tactics": R5_MODEL, "arms": list(ARMS), "channels": list(CHANNELS),
            "seed": common.SEED, "event_order": list(common.EVENTS),
            "training_anchor_reconstruction_max_error": reconstruction,
            "split": "Original 62 training, 14 reused validation and 15 reused historical test matches.",
            "metrics": "metrics.csv; paired_intervals.csv; interaction.csv; dose_dashboard.csv",
            "command": f'python "{common.text_path(Path(__file__))}" --reserve-selection '
                       f'"{common.text_path(selection)}" --reserve-sha256 {digest} --output "{common.text_path(out)}"',
            "environment": {library: version(library) for library in (
                "pandas", "numpy", "scipy", "scikit-learn", "pyarrow"
            )},
            "source": sources, "inputs": list({entry["path"]: entry for entry in inputs}.values()),
            "outputs": [common.file_record(path, stage) for path in sorted(stage.iterdir())],
            "limitations": [
                "The reused splits cannot confirm adoption or causal effects.",
                "The R5 contextual covariates are from the Shuttle adaptation. The archived R5 refit is an extra "
                "test-only reference, distinct from the factorized tactics arm.",
                "Measured work uses calibrated contact-to-contact displacement and a fixed work proxy. The "
                "broadcast gaps do not identify physiological rest, and the work proxy does not measure metabolism.",
                "The original Shuttle 16-zone anchor and complete R5 contextual fields are unavailable for BFMD.",
            ],
        })
        stage.rename(out)
    print(f"Historical factorial for {selected} saved to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reserve-selection", type=Path, required=True)
    parser.add_argument("--reserve-sha256", required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.reserve_selection.resolve(), args.reserve_sha256, args.output.resolve())


if __name__ == "__main__":
    main()

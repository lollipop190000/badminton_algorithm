"""Replay an archived opponent comparison and write every simulated stroke."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from compare_integrated_cql import ROOT, cases, initial_distribution, load_grid
from src.axelsen_opponent import load_profile, with_axelsen_opponent
from src.budget_cql_contract import MID_RALLY_ACTIONS, digest, verify_dataset, verify_training
from src.budget_policy_comparison import (
    CQLPolicy, EnergyPolicy, SwappedGrid, load_common_system, player_symmetric, rollout,
)
from src.build_budget_cql import write_json
from src.opponent_profile import verify_mirrored_roles


ORIGINAL = {"M0": "axelsen-46834279922-1", "M3": "axelsen-m3-fixed400-46841673710-1"}
REGULAR = {"M0": "20261104-common-model-refined", "M3": "20261105-common-model-resolution400"}
EVENTS = ["continues", "actor_error", "actor_winner", "A_budget_exhausted",
          "B_budget_exhausted", "both_budgets_exhausted"]


class StrokeTrace:
    def __init__(self, condition, policy, parity):
        self.condition = condition
        self.policy = policy
        self.parity = parity
        self.rows = []

    def record(self, step, ids, state, parity, a, b, actions, out):
        self.rows.append(dict(
            rally_index=ids.astype(np.int32),
            stroke_no=np.full(len(ids), step + 4, dtype=np.int16),
            actor_is_our=parity == self.parity,
            state_before=state.astype(np.uint16),
            action_id=actions.astype(np.uint8),
            budget_a_before=a,
            budget_b_before=b,
            budget_a_after=out["a"],
            budget_b_after=out["b"],
            cost_a=out["cost_a"],
            cost_b=out["cost_b"],
            state_after=out["i"].astype(np.uint16),
            terminal_event=out["event"],
            terminal_reward_a=out["reward_A"].astype(np.int8),
        ))

    def to_table(self, result):
        columns = {key: np.concatenate([batch[key] for batch in self.rows])
                   for key in self.rows[0]}
        ids, events = columns["rally_index"], columns["terminal_event"]
        end = events != 0
        end_ids = ids[end]
        n = len(result["outcome_A"])
        if (not np.array_equal(np.bincount(ids, minlength=n), result["steps"])
                or not np.array_equal(np.bincount(end_ids, minlength=n), np.ones(n))
                or not np.array_equal((columns["terminal_reward_a"][end] + 1) / 2,
                                      result["outcome_A"][end_ids])):
            raise ValueError("Stroke log differs from the rollout outcomes or lengths")
        end_events = np.zeros(n, dtype=np.uint8)
        end_events[end_ids] = events[end]
        for side, event in (("a", 3), ("b", 4)):
            costs = np.bincount(ids, weights=columns[f"cost_{side}"], minlength=n)
            if (not np.allclose(costs, result[f"cost_{side}"], rtol=0, atol=1e-10)
                    or not np.array_equal((end_events == event) | (end_events == 5),
                                          result[f"exhaust_{side}"])):
                raise ValueError(f"Stroke log differs from player {side} costs or exhaustion")
        columns["condition"] = np.full(len(ids), self.condition, dtype=np.uint8)
        columns["policy"] = [self.policy] * len(ids)
        action = columns["action_id"]
        columns["shot_type"] = np.asarray(MID_RALLY_ACTIONS)[action // 16]
        columns["target_zone"] = (action % 16 + 1).astype(np.uint8)
        return pa.table(columns), end_events


def compare_archive(result, archive, policy):
    report = {}
    for key, actual in result.items():
        expected = archive[f"{policy}__{key}"]
        if key.startswith("cost_"):
            report[f"{key}_max_abs_error"] = float(np.max(np.abs(actual - expected)))
        else:
            report[f"{key}_different"] = int(np.count_nonzero(actual != expected))
    return report


def run_condition(case_id, case, seed, initial, controllers, kernel, original, directory,
                  check_trace, *, opponent="axelsen"):
    directory.mkdir(exist_ok=True)
    clock = time.perf_counter()
    a, b, parity = case["a"], case["b"], case["parity"]
    n = len(initial)
    trial_seed = seed + case_id * 1000 + 1
    records, files = {}, {}
    with ExitStack() as stack:
        writers = {}
        for name, policy in controllers.items():
            trace = StrokeTrace(case_id, name, parity)
            result = rollout(kernel, policy, initial, parity, a, b, trial_seed, record=trace.record)
            if check_trace:
                plain = rollout(kernel, policy, initial, parity, a, b, trial_seed)
                if any(not np.array_equal(result[key], plain[key]) for key in plain):
                    raise ValueError("Recording changed the simulation")
            shots, end_events = trace.to_table(result)
            our = result["outcome_A"] if parity else 1 - result["outcome_A"]
            rallies = pa.table(dict(
                condition=np.full(n, case_id, dtype=np.uint8),
                rally_index=np.arange(n, dtype=np.int32),
                policy=[name] * n,
                initial_state=initial.astype(np.uint16),
                initial_parity=np.full(n, parity, dtype=np.uint8),
                initial_budget_a=np.full(n, a),
                initial_budget_b=np.full(n, b),
                terminal_event=end_events,
                winner=np.where(our == 1, "our", np.where(our == 0, opponent, "draw")),
                **result,
            ))
            for kind, table in (("shots", shots), ("rallies", rallies)):
                if kind not in writers:
                    writers[kind] = stack.enter_context(pq.ParquetWriter(
                        directory / f"{kind}.partial", table.schema, compression="zstd",
                        compression_level=3, use_byte_stream_split=[
                            column for column in table.column_names if pa.types.is_float64(table.schema.field(column).type)
                        ],
                        use_dictionary=["policy", "shot_type"] if kind == "shots" else ["policy", "winner"],
                    ))
                writers[kind].write_table(table)
            records[name] = dict(shots=shots.num_rows, rallies=rallies.num_rows, archive=compare_archive(result, original, name))
    for kind in writers:
        final = directory / f"{kind}.parquet"
        (directory / f"{kind}.partial").replace(final)
        count = pq.ParquetFile(final).metadata.num_rows
        if count != sum(row[kind] for row in records.values()):
            raise ValueError(f"Incomplete {kind} file")
        files[kind] = dict(name=final.name, bytes=final.stat().st_size, rows=count, sha256=digest(final))
    receipt = dict(condition=case_id, initial_condition=case, policies=records, files=files,
                   logging_invariance_checked=check_trace, elapsed_seconds=time.perf_counter() - clock)
    temporary = directory / "condition.partial"
    write_json(temporary, receipt)
    temporary.replace(directory / "condition.json")
    return receipt


def verified_receipt(path):
    receipt = json.loads(path.read_text(encoding="utf-8"))
    for spec in receipt["files"].values():
        output = path.parent / spec["name"]
        if (output.stat().st_size != spec["bytes"] or digest(output) != spec["sha256"]
                or pq.ParquetFile(output).metadata.num_rows != spec["rows"]):
            raise ValueError(f"Previously completed output differs from receipt: {output}")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(ORIGINAL), required=True)
    parser.add_argument("--opponent", choices=("axelsen", "regular"), default="axelsen")
    parser.add_argument("--grid", type=Path, required=True, help="Restored integrated_A.npy")
    parser.add_argument("--old-results", type=Path, help="Archived paired_episodes directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only-condition", type=int, choices=range(32))
    args = parser.parse_args()
    started = time.perf_counter()
    research = ROOT.parent
    run_name = f"20261104-budget-cql-integrated-{args.model}-codex"
    topic_results = research / "03_cql_v2_policy/results"
    if args.opponent == "axelsen":
        reference = topic_results / "runs/20261202-axelsen-opponent-comparison"
        original = reference / ORIGINAL[args.model]
    else:
        original = topic_results / "budget_cql/runs" / run_name / "comparison" / REGULAR[args.model]
    old_results = args.old_results or original / "paired_episodes"
    previous = json.loads((original / "config.json").read_text(encoding="utf-8"))
    grid_reference = json.loads((original / "large_artifacts.json").read_text(encoding="utf-8"))["artifacts"][0]
    if args.grid.stat().st_size != grid_reference["bytes"] or digest(args.grid) != grid_reference["sha256"]:
        raise ValueError("Restored grid differs from the archived experiment")
    run = ROOT / "outputs/budget_cql/runs" / run_name
    training = run / "training/20261104-full-5seeds"
    verify_dataset(run)
    verify_training(training, run)
    contract = json.loads((run / "dataset_contract.json").read_text(encoding="utf-8"))
    trained = json.loads((training / "training_summary.json").read_text(encoding="utf-8"))
    if (contract["cost_fingerprint"] != previous["cost_fingerprint"]
            or digest(training / "RUN.json") != previous["training_run_sha256"]):
        raise ValueError("The archived cost or CQL training inputs have changed")
    system, nominal = load_common_system(ROOT, run)
    profile_sha = None
    if args.opponent == "axelsen":
        profile_path = reference / "profile.npz"
        profile_sha = digest(profile_path)
        if profile_sha != previous["opponent_profile"]["sha256"]:
            raise ValueError("Opponent profile differs from the archived experiment")
        profile = load_profile(profile_path)
        system_a, kernel_a = with_axelsen_opponent(system, nominal, profile, 0)
        system_b, kernel_b = with_axelsen_opponent(system, nominal, profile, 1)
        verify_mirrored_roles(system_a, kernel_a, system_b, kernel_b)
    else:
        if previous.get("opponent_profile") is not None or not player_symmetric(system, nominal):
            raise ValueError("Expected the archived regular opponent with player-exchange symmetry")
        system_a = system_b = system
        kernel_a = kernel_b = nominal
    grid = load_grid(args.grid.with_suffix(""))
    controllers = {
        "A": {"energy": EnergyPolicy(system_a, grid)},
        "B": {"energy": EnergyPolicy(system_b, SwappedGrid(grid))},
    }
    torch.set_num_threads(min(4, torch.get_num_threads()))
    for cp in trained["policies"]:
        policy = CQLPolicy(training / cp["checkpoint"], nominal.masks, contract["cost_fingerprint"], "cpu")
        for side in controllers:
            controllers[side][f"cql_seed{cp['seed']}"] = policy
    kernels = {"A": kernel_a, "B": kernel_b}
    dist = initial_distribution()
    conditions = cases(contract, False)
    output = args.output / args.model
    output.mkdir(parents=True, exist_ok=True)
    provenance = dict(
        model=args.model, seed=previous["seed"], samples=previous["samples"], conditions=len(conditions),
        policies=list(controllers["A"]), replay_does_not_solve_grid=True, sensitivity=False,
        opponent=args.opponent, archived_comparison=original.relative_to(research).as_posix(),
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=research, text=True).strip(),
        source_sha256={str(path.relative_to(ROOT)): digest(path) for path in
                       (Path(__file__).resolve(), ROOT / "src/budget_policy_comparison.py")},
        grid_sha256=grid_reference["sha256"], profile_sha256=profile_sha,
        training_sha256=previous["training_run_sha256"], cost_fingerprint=previous["cost_fingerprint"],
        environment=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__, platform=platform.system()),
    )
    config = output / "config.json"
    if config.exists() and json.loads(config.read_text(encoding="utf-8")) != provenance:
        raise ValueError("Output already belongs to another configuration")
    write_json(config, provenance)
    print(f"{args.model} ready in {time.perf_counter() - started:.1f}s, restored grid is memory-mapped", flush=True)
    receipts = []
    selected = range(len(conditions)) if args.only_condition is None else (args.only_condition,)
    for case_id in selected:
        case = conditions[case_id]
        parity, side = case["parity"], "A" if case["parity"] else "B"
        directory = output / f"condition_{case_id:03d}"
        done = directory / "condition.json"
        if done.exists():
            receipts.append(verified_receipt(done))
            continue
        q = dist[dist.parity.eq(parity)]
        initial = np.random.default_rng(previous["seed"] + case_id * 1000).choice(
            q.state.to_numpy(int), size=previous["samples"], p=q.probability
        )
        with np.load(old_results / f"condition_{case_id:03d}.npz") as archive:
            if not np.array_equal(initial, archive["initial_states"]):
                raise ValueError(f"Initial states differ from original condition {case_id}")
            result = run_condition(
                case_id, case, previous["seed"], initial, controllers[side], kernels[side],
                archive, directory, check_trace=args.only_condition is not None, opponent=args.opponent,
            )
        receipts.append(result)
        sizes = sum(file["bytes"] for file in result["files"].values())
        print(f"{args.model} condition {case_id+1}/{len(conditions)} saved {sizes/1e6:.2f} MB"
              f" in {result['elapsed_seconds']:.1f}s", flush=True)
    if args.only_condition is None:
        write_json(output / "RUN.json", dict(
            **provenance, terminal_event_codes=dict(enumerate(EVENTS)), results=receipts,
            rows={kind: sum(row["files"][kind]["rows"] for row in receipts) for kind in ("shots", "rallies")},
            elapsed_seconds=time.perf_counter() - started,
        ))


if __name__ == "__main__":
    main()

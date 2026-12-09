"""Recompute the M0/M3 strength comparison from a prepared checkout and three prior raw ZIPs."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from numba import config as numba_config, set_num_threads

PUBLISHED_RUN = "20261209-response-strengths-v1"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--prior-assets", type=Path, required=True, help="Three M0 ZIPs from m0-incoming-raw-20261209")
    p.add_argument("--threads", type=int, default=min(8, numba_config.NUMBA_NUM_THREADS))
    args = p.parse_args()
    if not 1 <= args.threads <= numba_config.NUMBA_NUM_THREADS:
        p.error(f"Choose 1 to {numba_config.NUMBA_NUM_THREADS} available Numba threads")
    # The archived energy module requests this pool size during import. Preserve
    # the actual compute limit even on hosts with a smaller affinity or cap.
    legacy_pool = min(8, os.cpu_count() or 1)
    if numba_config.NUMBA_NUM_THREADS < legacy_pool:
        env = dict(os.environ, NUMBA_NUM_THREADS=str(legacy_pool))
        cmd = [sys.executable, "-m", "src.strength_study", *sys.argv[1:], "--threads", str(args.threads)]
        subprocess.run(cmd, env=env, check=True)
        return
    from src.incoming_baseline_archive import digest, restore as rebuild_m0
    from src.incoming_rollout_assets import restore as restore_m0_raw
    from src.stamina_environment import REPO, TOPIC
    from src.strength_baseline import prepare as prepare_grids
    from src.strength_logged_baseline import evaluate_m3, restore_m0 as restore_logged
    from src.strength_logged_summary import summarize as summarize_logged
    from src.strength_observed import prepare as prepare_receipts
    from src.strength_rollout import MODELS, audit_m3_baseline, baseline
    from src.strength_rollout_assets import CONFIGS, REFERENCE_RUN, prepare as pack, prior_source, reference_catalog
    from src.strength_rollout_summary import summarize as summarize_rollouts
    set_num_threads(args.threads)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,88}", args.run_id):
        p.error("Use a simple unique run ID")
    results = TOPIC / "results/runs" / args.run_id
    work = args.work_dir.resolve() / args.run_id
    if work.exists() or results.exists():
        p.error("Choose a fresh run ID for the work and results directories")
    published = results.parent / PUBLISHED_RUN
    prior = results.parent / REFERENCE_RUN
    prior_assets = args.prior_assets.resolve()
    archived = {}
    for policy in ("baseline", "zone", "incoming"):
        meta = reference_catalog(prior, policy)
        archived[policy] = prior_assets / meta["filename"]
        if not archived[policy].is_file():
            p.error(f"Missing prior raw ZIP: {archived[policy]}")
    protocol_path = published / "protocol.json"
    binding = json.loads((published / "RUN.json").read_bytes())["config"]
    if binding["path"] != protocol_path.name or digest(protocol_path) != binding["sha256"]:
        raise ValueError("Published strength protocol does not match its run record")
    frozen = json.loads(protocol_path.read_bytes())
    frozen["run_id"] = args.run_id
    frozen["public_raw_release"] = None
    results.mkdir()
    work.mkdir(parents=True)
    (results / "protocol.json").write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    raw, reference_raw, scratch = work / "raw", work / "prior-raw", work / "grids"
    scratch.mkdir()
    runtime = REPO / ".runtime"
    for policy, archive in archived.items():
        restore_m0_raw(prior, archive, reference_raw, policy)
    rebuild_m0(REPO, runtime, None, rebuild=True, manifest_path=prior / "m0-baseline-rebuild.json")
    prepare_grids(REPO, runtime, "M3_v2", published / "m3-baseline-sidecars.json")
    prepare_receipts(REPO, results / "calibration")
    restore_logged(REPO, results)
    evaluate_m3(REPO, results)
    baseline(runtime, results, raw, "M3_v2", range(32))
    audit_m3_baseline(runtime, results, raw).to_csv(results / "strength_m3_baseline_reproduction.csv", index=False)
    subprocess.run([sys.executable, "-m", "src.strength_zero_check", "--scratch", str(scratch),
                    "--output", str(results / "M3_v2/lambda_zero_audit.json"), "--threads", str(args.threads)], check=True)
    for model in MODELS:
        for strength, policy in CONFIGS:
            if policy != "baseline" and not prior_source(model, strength, policy):
                subprocess.run([sys.executable, "-m", "src.strength_experiment", "--model", model,
                                "--strength", strength, "--policy", policy, "--results", str(results),
                                "--raw", str(raw), "--scratch", str(scratch), "--threads", str(args.threads)], check=True)
            pack(results, raw, prior, reference_raw, work / "release-assets", model, strength, policy)
    summarize_logged(results)
    for name, frame in summarize_rollouts(results, raw, prior, reference_raw).items():
        frame.to_csv(results / (name + ".csv"), index=False, lineterminator="\r\n")
    from src.strength_evidence import finalize
    finalize(REPO, results)
    print(f"Validated {results}; raw files in {work}", flush=True)


if __name__ == "__main__":
    main()

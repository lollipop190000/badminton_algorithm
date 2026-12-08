"""Reproduce or verify the archived environment-C grids used by the strength study."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from src.incoming_baseline_archive import check_file, install, output_path


def archived_grids(repo, model):
    runs = repo / "14_stamina_policy_integration/results/runs"
    run_id = f"20261125-updated-stamina-bellman-{model[:2].lower()}-all-codex"
    references = json.loads((runs / run_id / "config.json").read_bytes())["bellman_run"]
    selected = {}
    for reference in references:
        root = runs / reference
        with (root / "stamina_bellman_validation.csv").open(encoding="utf-8-sig", newline="") as stream:
            validations = list(csv.DictReader(stream))
        artifacts = json.loads((root / "stamina_bellman_grid_artifacts.json").read_bytes())
        for row in validations:
            if row["model_id"] != model or row["parity"] != "1" or row["passed"].lower() != "true":
                continue
            pair = (int(row["p_A"]), int(row["p_B"]))
            if pair in selected:
                continue  # The archived evaluation used the first passing run in its config.
            (entry,) = [item for item in artifacts if item["model_id"] == model and
                        (item["p_A"], item["p_B"]) == pair]
            stem = f"{model}_C_p{pair[0]}_p{pair[1]}_A"
            parent = Path("outputs/stamina_bellman_grids") / entry.get("source_run", reference)
            specs = {}
            for f in entry["files"]:
                relative = Path(f["path"]).relative_to(".runtime")
                if relative.parent != parent or relative.stem != stem:
                    raise ValueError(f"Unexpected historical artifact {relative}")
                specs[relative.suffix] = dict(f, relative=relative.as_posix())
            if set(specs) != {".json", ".npy"} or specs[".npy"]["path"] != row["grid_file"]:
                raise ValueError(f"Invalid historical artifact record for {pair}")
            selected[pair] = (reference, row["intervals"], specs)
    if set(selected) != {(a, b) for a in (25, 50, 75, 90) for b in (25, 50, 75, 90)}:
        raise ValueError(f"Incomplete {model} baseline archive")
    return selected


def prepare(repo, runtime, model, metadata_file, source_runtime=None, generate_metadata=False):
    rows = archived_grids(repo, model)
    metadata = {} if generate_metadata else json.loads(metadata_file.read_bytes())
    if generate_metadata and (source_runtime is None or metadata_file.exists()):
        raise ValueError("Provide an existing archive and a fresh path for metadata export")
    kernel = None
    for (a, b), (_, shape, specs) in rows.items():
        key = f"p{a}_p{b}"
        array, sidecar = specs[".npy"], specs[".json"]
        if generate_metadata:
            metadata[key] = output_path(source_runtime, sidecar["relative"]).read_bytes().decode("utf-8")
        meta = metadata[key].encode("utf-8")
        if len(meta) != sidecar["bytes"] or hashlib.sha256(meta).hexdigest() != sidecar["sha256"]:
            raise ValueError(f"Historical grid metadata mismatch for {key}")
        target = output_path(runtime, array["relative"])
        side_target = output_path(runtime, sidecar["relative"])
        target.parent.mkdir(parents=True, exist_ok=True)
        for existing, spec in ((target, array), (side_target, sidecar)):
            if existing.exists() and not check_file(existing, spec):
                raise FileExistsError(f"Existing file differs from archived grid: {existing}")
        if not target.exists() or not side_target.exists():
            with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
                local = Path(temporary) / target.name
                if not target.exists():
                    if source_runtime is not None:
                        src = output_path(source_runtime, array["relative"])
                        try:
                            os.link(src, local)
                        except OSError:
                            shutil.copyfile(src, local)
                    else:
                        from src.stamina_bellman import solve_value_grid
                        from src.stamina_environment import build_environments
                        if kernel is None:
                            kernel = build_environments(repo / ".runtime", model)[2]["C"]
                        totals = json.loads(meta)
                        grid = solve_value_grid(kernel, totals["budget_a"], totals["budget_b"],
                                                intervals=tuple(map(int, shape.split("x"))), storage_path=local)
                        grid.values.flush()
                        grid.values._mmap.close()
                    if not check_file(local, array):
                        raise ValueError(f"Historical .npy SHA-256 mismatch for {model} {key}")
                    install(local, target, array)
                if not side_target.exists():
                    staged = Path(temporary) / side_target.name
                    staged.write_bytes(meta)
                    install(staged, side_target, sidecar)
        print(f"{model} {key} verified", flush=True)
    if generate_metadata:
        metadata_file.parent.mkdir(parents=True, exist_ok=True)
        with metadata_file.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(metadata, stream, indent=2)
            stream.write("\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--runtime", type=Path, help="Output location; defaults to the prepared .runtime")
    p.add_argument("--model", choices=("M0_v2", "M3_v2"), required=True)
    p.add_argument("--metadata", type=Path, required=True, help="Small versioned sidecar catalog")
    p.add_argument("--source-runtime", type=Path, help="Reuse previously solved grids after SHA-256 verification")
    p.add_argument("--export-metadata", action="store_true", help="Capture sidecar catalog from the original archive")
    args = p.parse_args()
    repo = args.repo.resolve()
    prepare(repo, (args.runtime or repo / ".runtime").resolve(), args.model, args.metadata,
            args.source_runtime.resolve() if args.source_runtime else None, args.export_metadata)


if __name__ == "__main__":
    main()

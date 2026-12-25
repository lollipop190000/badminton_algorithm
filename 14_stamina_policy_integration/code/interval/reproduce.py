"""Regenerate the full-grid comparisons using the included local input tables."""

from run_grid import *
from evaluate_all import runset
from shutil import copyfile

if __name__ == "__main__":
    set_num_threads(8)
    d = ready("M0")
    spec = json.loads((folder / "models.json").read_text(encoding="utf8"))
    requested = sys.argv[1:] or list(spec)
    assert "base" in spec and all(name in spec for name in requested)
    names = list(dict.fromkeys(["base"] + requested))
    for name in names:
        args = spec[name]
        if name == "base" and (cache / "M0_long_short_10.npy").is_file():
            continue
        if not (save / f"{name}.npy").exists() or not (save / f"{name}.json").exists():
            train_full(d, name, args)
        rec = json.loads((save / f"{name}.json").read_text())
        assert rec["args"] == args and rec["sha256"] == sha(save / f"{name}.npy")
        if name == "base":
            # The earlier evaluation code expects this path in the scratch directory.
            target = cache / "M0_long_short_10.npy"
            if target.is_file():
                assert sha(target) == rec["sha256"]
            else:
                copyfile(save / f"{name}.npy", target)
    runset(names, "_replay")

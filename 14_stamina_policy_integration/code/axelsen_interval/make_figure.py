"""Draw the six paths from the conditional responses in ax.json."""

from pathlib import Path
import json, sys, math, tempfile, subprocess, shutil

here = Path(__file__).resolve().parent
source = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
if out.is_relative_to(here.parents[2]):
    raise SystemExit("Use an external output folder")
out.mkdir(exist_ok=True, parents=True)


def split(act):
    key, z = act.split(" Z")
    assert 1 <= int(z) <= 16
    return key, int(z)


cases = json.loads(source.read_text(encoding="utf-8"))
seq = []
for n, case in enumerate(cases, 1):
    assert case["id"] == n and len(case["history"]) == 3
    r = case["responses"][0]
    assert r["p"] == max(v["p"] for v in case["responses"])
    assert math.isclose(r["reach6"] / case["arrival6"], r["p"], rel_tol=1e-6)
    a, b = split(case["first"])
    c, d = split(r["shot"])
    e, f = split(r["next"])
    seq.append(
        dict(
            row=dict(history=case["history"], shot=a, target=b),
            first_continues=case["arrival6"] > 0,
            returns=[
                dict(
                    reply_shot=c,
                    reply_target=d,
                    probability=r["p"],
                    next_shot=e,
                    next_target=f,
                )
            ],
        )
    )
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "display.json"
    path.write_text(json.dumps({"entries": seq}, indent=2), encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            str(here / "plot_axelsen_rally_sequences.py"),
            "--input",
            str(path),
            "--output",
            str(tmp),
        ],
        check=True,
    )
    shutil.copyfile(
        Path(tmp) / "axelsen-rally-sequences-player-movement.pdf", out / "six_paths.pdf"
    )

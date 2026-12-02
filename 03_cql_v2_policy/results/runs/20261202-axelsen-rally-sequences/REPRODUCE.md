# Axelsen rally-sequence figure

The figure uses the six most frequent A-to-hit histories from the published M0 starting distribution, with ties ordered by state ID. Both players start with the smallest equal budget in the nominal comparison. The solver reuses the original grid spacing and computes only the prefix needed at that budget. Movement arrows connect successive reception zones on the same player's side.

Run these commands from the repository root in the environment specified by `requirements-ci.txt`. Set these paths to an output directory for the reproduction.

```bash
out="$PWD/reproduced-axelsen-rally-sequences"
mkdir -p "$out"
python run.py exec -m scripts.extract_axelsen_rally_sequences --output "$out/sequences.json"
python run.py exec -m scripts.plot_axelsen_rally_sequences --input "$out/sequences.json" --output "$out"
```

`sequences.json` lists all positive-probability reply shot and zone pairs for which play reaches our next turn. Each row records the resulting budgets and follow-up action. The figure uses the first reply in descending probability order. The preceding [Axelsen comparison](../20261202-axelsen-opponent-comparison/REPRODUCE.md) provides the fitted profile, comparison inputs, and M0 configuration.

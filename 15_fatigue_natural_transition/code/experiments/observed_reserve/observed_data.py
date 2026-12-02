"""Read exact historical energy ledgers and align them to physical athletes."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

SOURCE = Path(__file__).resolve().parent
sys.path.insert(0, str(SOURCE.parent / "fatigue_reserve"))
from reserve_data import POSITION_COLUMNS, SHUTTLE, TRAINING_COLUMNS, load_shuttle_reserve  # noqa: E402

TOPIC = SOURCE.parents[2]
ARCHIVE = TOPIC / "results/runs/20261201-natural-v3"
LEDGER = ARCHIVE / "clock_corrected_pre_shot_load.parquet"
KEYS = ["match_id", "set_id", "rally_id", "stroke_no"]
LEDGER_FIELDS = tuple(
    f"{mode}_{term}_{role}"
    for mode in ("M0", "M3") for term in ("D", "incoming_move") for role in ("A", "B")
)
ALIGNED_LEDGER_FIELDS = tuple(field.lower() for field in LEDGER_FIELDS)
PREDICTOR_COLUMNS = (*TRAINING_COLUMNS, *ALIGNED_LEDGER_FIELDS, "ledger_supported")


def attach_ledger(contacts, source_roster, ledger):
    """Preserve observed costs by name when canonical A/B changes across clips."""
    source = source_roster[KEYS + ["player_A", "player_B"]].rename(
        columns={"player_A": "source_A", "player_B": "source_B"}
    )
    result = contacts.merge(source, on=KEYS, how="left", validate="one_to_one")
    roster_present = result[["source_A", "source_B", "player_a", "player_b"]].notna().all(axis=1)
    a = result["player_a"].str.strip().str.casefold()
    b = result["player_b"].str.strip().str.casefold()
    source_a = result["source_A"].str.strip().str.casefold()
    source_b = result["source_B"].str.strip().str.casefold()
    direct, reverse = a.eq(source_a) & b.eq(source_b), a.eq(source_b) & b.eq(source_a)
    if not (roster_present & (direct ^ reverse)).all():
        raise ValueError("Energy ledger names and observed physical athlete roles do not align")
    result = result.merge(ledger[KEYS + list(LEDGER_FIELDS)], on=KEYS, how="left", validate="one_to_one")
    for mode in ("M0", "M3"):
        for term in ("D", "incoming_move"):
            base = f"{mode}_{term}"
            a_cost, b_cost = result[base + "_A"], result[base + "_B"]
            result[base.lower() + "_a"] = np.where(reverse, b_cost, a_cost)
            result[base.lower() + "_b"] = np.where(reverse, a_cost, b_cost)
    result["ledger_supported"] = np.isfinite(result[list(ALIGNED_LEDGER_FIELDS)]).all(axis=1)
    return result.drop(columns=["source_A", "source_B", *LEDGER_FIELDS])


def load_observed_shuttle(split_names=("train", "validation"), *, ledger_path=LEDGER):
    contacts = load_shuttle_reserve(split_names=split_names)
    matches = contacts["match_id"].unique().tolist()
    roster_chunks = pd.read_csv(SHUTTLE, usecols=KEYS + ["player_A", "player_B"], chunksize=20_000)
    roster = pd.concat([part.loc[part["match_id"].isin(matches)] for part in roster_chunks],
                       ignore_index=True)
    ledger = pd.read_parquet(
        ledger_path, columns=KEYS + list(LEDGER_FIELDS), filters=[("match_id", "in", matches)],
    )
    result = attach_ledger(contacts, roster, ledger)
    result.attrs["inputs"] = [*contacts.attrs["inputs"], Path(ledger_path)]
    return result

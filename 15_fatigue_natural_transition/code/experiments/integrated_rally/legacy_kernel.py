"""Published topic-14 environment and behavior policy, on the caller's prefix."""

from functools import lru_cache
import sys

import numpy as np

from rally_data import ROOT

RUNTIME = ROOT / ".runtime"
ARCHIVE = ROOT / "03_cql_v2_policy/results/budget_cql/runs"
ENVIRONMENT = ROOT / "14_stamina_policy_integration/code/src/stamina_environment.py"
Q_DIR = ROOT / "05_energy_budget/results/fatigue_terminal"
REFIT = ROOT / "12_integrated_stamina_refit/results/runs/20261104-integrated-cost-fixed-q-refit"
MODELS = ("m0", "m3")
INPUTS = (ENVIRONMENT, Q_DIR/"baseline_train.npz", REFIT/"config.json", REFIT/"coefficients.csv",
          *(Q_DIR/"models/strict_development"/name for name in ("model.json", "parameters.npz")),
          *(ARCHIVE/f"20261104-budget-cql-integrated-{mode.upper()}-codex"/filename
            for mode in MODELS for filename in ("costs.npz", "common_mask.npy", "dataset_contract.json")))


def model_name(model_id):
    key = str(model_id).lower().removesuffix("_v2")
    if key not in MODELS:
        raise ValueError(f"Expected an archived M0 or M3 cost bundle, got {model_id!r}")
    return key


@lru_cache(maxsize=2)
def environment_pair(model_id):
    if not (RUNTIME / "data/splits/train.csv").is_file():
        raise FileNotFoundError("Prepare the repository with `python run.py prepare` before loading the historical kernel")
    old_code = ENVIRONMENT.parents[1]
    for path in (old_code, RUNTIME):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from src.budget_policy_comparison import player_symmetric
    from src.stamina_environment import build_environments

    system, strict, environments, _ = build_environments(RUNTIME, model_name(model_id).upper() + "_v2")
    if not player_symmetric(system, strict):
        raise ValueError("The archived kernel cannot be relabeled to server-relative A/B")
    return environments


def policy_joint(environment, states, actor_a):
    """Released focal behavior is support-masked; the other policy is unrestricted."""
    r, s = np.broadcast_arrays(np.asarray(actor_a, dtype=np.intp), np.asarray(states, dtype=np.intp))
    probability = environment.joint[r, s]
    support = environment.masks[s]
    probability = np.where((r == 0)[..., None] & ~support, 0., probability)
    return (probability / probability.sum(axis=-1, keepdims=True)).reshape(*s.shape, 8, 16)


def edge_cost(environment, states, shots, zones, actor_a):
    r, s, i, z = np.broadcast_arrays(np.asarray(actor_a, dtype=np.intp), states, shots, zones)
    a = environment.costs.cost_a[r, s, i, z-1]
    b = environment.costs.cost_b[r, s, i, z-1]
    return np.stack([np.where(r==1, a, b), np.where(r==1, b, a)], axis=-1)


def swing_cost(environment, states, shots, actor_a):
    r, s, i = np.broadcast_arrays(np.asarray(actor_a, dtype=np.intp), states, shots)
    a = environment.costs.terminal_a[r, s, i]
    b = environment.costs.terminal_b[r, s, i]
    return np.stack([np.where(r==1, a, b), np.where(r==1, b, a)], axis=-1)

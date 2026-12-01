import numpy as np
import pandas as pd

from followup import action_values, match_interval, step_cost_rewards
from external import net_status, incoming_and_prior, score_winner


def test_first_action_uses_fixed_continuation_with_role_flip():
    kernel = {
        "event": np.array([[[0.1, 0.2, 0.7], [0.5, 0.5, 0.0]]]),
        "receive": np.array([[[0.25, 0.75], [0.5, 0.5]]]),
    }
    value = np.array([[0.9, 0.8], [0.3, 0.7]])
    result = action_values(kernel, value, np.array([[0, 1]]))
    np.testing.assert_allclose(result, [[[0.62, 0.5]], [[0.6775, 0.5]]])


def test_last_shot_pays_swing_without_post_terminal_movement():
    kernel = {
        "event": np.array([[[0.1, 0.4, 0.5], [1.0, 0.0, 0.0]]]),
        "receive": np.array([[[0.25, 0.75], [0.5, 0.5]]]),
    }
    total = np.full((2, 2, 1, 2, 2), 20.0)
    total[0, 0, 0, 0] = [18., 26.]
    rewards, movement = step_cost_rewards(kernel, total, np.array([8., 10.]))
    np.testing.assert_allclose(rewards[0, 0, 0], [16., 10.])
    np.testing.assert_allclose(movement[0, 0, 0], [8., 0.])
    np.testing.assert_allclose(rewards[0, 1, 0], [10., 0.])


def test_match_interval_resamples_matches_and_weights_by_row_count():
    sampled = pd.DataFrame({"match_id": ["a", "b", "b", "b"], "delta": [1., -1., -1., -1.]})
    result = match_interval(sampled, "delta")
    assert result["mean"] == -0.5
    assert result["matches"] == 2
    assert result["ci_low"] == -1.
    assert result["ci_high"] == 1.


def test_network_contact_after_first_bounce_does_not_label_net_fault():
    assert net_status(50, 90, 30., "B", "B", [(54, "bounce"), (56, "net_hit")]) == 0
    assert net_status(50, 90, 30., "A", "B", [(54, "net_hit"), (56, "bounce")]) == 1
    assert np.isnan(net_status(50, 90, 30., "B", "B", [(54, "net_hit")]))


def test_five_second_window_excludes_incoming_movement_and_missing_old_parts():
    times = np.array([0., 4., 6., 7.])
    positions = np.column_stack([times, np.zeros_like(times), np.zeros_like(times), times * 2])
    dist, _, prior, valid = incoming_and_prior(times, positions)
    np.testing.assert_allclose(dist[-1], [1., 2.])
    np.testing.assert_allclose(prior[-1], [5., 10.])
    assert valid[-1]
    positions[0] = np.nan
    assert not incoming_and_prior(times, positions)[-1][-1]


def test_score_winner_requires_one_point_and_agrees_with_direct_label():
    assert score_winner((10, 9), (10, 10), None) == "player2"
    assert score_winner((10, 9), (10, 10), "player1") is None
    assert score_winner((10, 9), (11, 10), None) is None
    assert score_winner(None, (10, 10), None) is None

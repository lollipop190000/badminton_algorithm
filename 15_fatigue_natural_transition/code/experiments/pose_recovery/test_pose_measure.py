import unittest

import numpy as np

from pose_ground import CourtCalibration, preceding_segment
from pose_measure import INDEX, recovery_response


def motion(recovery_at):
    # Bend the knee sideways with fixed hip and ankle. Both legs advance together.
    pts = np.zeros((29, len(INDEX), 3))
    pts[:, :, 2] = .9
    for leg, lead in (("left", 16), ("right", 0)):
        for j in range(len(pts)):
            axis = 50 + 2 * j + lead
            bent = 9 <= j < recovery_at
            for joint, x, y in (("shoulder", axis, 0), ("hip", axis, 22),
                                ("knee", axis + (18 if bent else 0), 36), ("ankle", axis, 50)):
                pts[j, INDEX[f"{leg}_{joint}"], :2] = (x, y)
    return pts, np.full(29, 100.)


class RecoveryTests(unittest.TestCase):
    def test_native_half_recovery_and_reflection_keep_the_same_elapsed_time(self):
        points, height = motion(13)
        first = recovery_response(points, height)
        self.assertEqual((first["leg"], first["reason"], first["censored"]), ("left", "observed", False))
        self.assertAlmostEqual(first["response_seconds"], 4 / 30)
        reverse = [i + 1 if i % 2 == 0 else i - 1 for i in range(len(INDEX))]
        mirrored = points[:, reverse].copy()
        mirrored[:, :, 0] *= -1
        second = recovery_response(mirrored, height)
        self.assertEqual(second["leg"], "right")
        self.assertEqual(second["response_seconds"], first["response_seconds"])

    def test_censor_preserves_slow_motion_while_confidence_gaps_are_missing(self):
        points, height = motion(29)
        observed = recovery_response(points, height)
        self.assertTrue(observed["censored"])
        self.assertEqual(observed["response_seconds"], .5)
        points[16:19, INDEX["left_knee"], 2] = .3
        self.assertEqual(recovery_response(points, height)["reason"], "incomplete_recovery")

    def test_only_the_past_camera_observation_can_enter_current_position(self):
        corners = np.array([[100, 100], [710, 100], [710, 770], [100, 770]])
        sample = {"frame_idx": 90, "corners": corners, "flag": "valid", "fit_score": .8}
        future = dict(sample, frame_idx=120, corners=corners + 100)
        court = CourtCalibration({"fps": 30, "valid_thr": .5, "frames": [sample, future]})
        feet = np.array([[395, 266, .8], [415, 269, .9]])
        x, y, stamp, flag = court.project(118, feet, "top")
        self.assertEqual((stamp, flag), (90, "valid"))
        self.assertAlmostEqual(x, 0, places=5)
        self.assertAlmostEqual(y, 3.35, places=5)
        self.assertFalse(court.stable_window(108, 124))
        self.assertEqual(court.project(89, feet, "top")[-1], "no_recent_geometry")
        self.assertEqual(court.project(118, feet, "bottom")[-1], "outside_player_half")

    def test_role_switch_retains_each_players_trajectory(self):
        previous = dict(rally_id="a", frame=100, side="top", player="A",
                        actor_court_x=1., actor_court_y=2., receiver_court_x=-1., receiver_court_y=3.,
                        actor_ground_pose_frame=97, receiver_ground_pose_frame=97)
        current = dict(previous, frame=115, side="bottom", player="B", actor_court_x=-1.75,
                       actor_court_y=3., receiver_court_x=1., receiver_court_y=3.25,
                       actor_ground_pose_frame=112, receiver_ground_pose_frame=112)
        result = preceding_segment(current, previous)
        self.assertEqual((result["segment_flag"], result["actor_distance_m"], result["receiver_distance_m"]),
                         ("observed", .75, 1.25))
        self.assertEqual(preceding_segment(dict(current, player="A"), previous)["segment_flag"],
                         "side_identity_conflict")
        self.assertEqual(preceding_segment(dict(current, rally_id="b"), previous)["segment_flag"], "first_contact")


if __name__ == "__main__":
    unittest.main()

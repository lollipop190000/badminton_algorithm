"""Causal court calibration and same-player segments from two observed ankles."""
import cv2
import numpy as np


WORLD_CORNERS = np.float32([[0., 0.], [6.1, 0.], [6.1, 13.4], [0., 13.4]])


class CourtCalibration:
    """Use the latest native camera sample available at the requested frame."""

    def __init__(self, data):
        if data["fps"] != 30:
            raise ValueError("Unexpected court sampling clock")
        samples = sorted(data["frames"], key=lambda item: item["frame_idx"])
        self.frames = np.array([sample["frame_idx"] for sample in samples])
        if len(self.frames) == 0 or np.any(np.diff(self.frames) <= 0):
            raise ValueError("Non-unique or missing camera sample")
        self.entries = []
        for sample in samples:
            corners = np.asarray(sample.get("corners"), dtype=np.float32)
            flag = sample["flag"]
            matrix = None
            if flag == "valid":
                if (not np.isfinite(sample["fit_score"]) or sample["fit_score"] < data["valid_thr"]
                        or corners.shape != (4, 2) or not np.isfinite(corners).all()
                        or not cv2.isContourConvex(corners) or abs(cv2.contourArea(corners)) < 10000):
                    flag = "unreliable_geometry"
                else:
                    matrix = cv2.getPerspectiveTransform(corners, WORLD_CORNERS)
            self.entries.append((matrix, flag, corners))

    def latest(self, frame):
        return int(np.searchsorted(self.frames, frame, side="right")) - 1

    def project(self, frame, feet, side):
        i = self.latest(frame)
        if i < 0 or frame - self.frames[i] > 30:
            return np.nan, np.nan, np.nan, "no_recent_geometry"
        stamp = int(self.frames[i])
        matrix, flag, _ = self.entries[i]
        if matrix is None:
            return np.nan, np.nan, stamp, flag
        if not np.isfinite(feet).all() or np.min(feet[:, 2]) < .5:
            return np.nan, np.nan, stamp, "unobserved_ankles"
        pixel = feet[:, :2].mean(axis=0)
        u, v, w = matrix @ [*pixel, 1.]
        if not np.isfinite([u, v, w]).all() or abs(w) < 1e-8:
            return np.nan, np.nan, stamp, "singular_projection"
        x, y = u / w, v / w
        lateral, depth = (3.05 - x, y) if side == "top" else (x - 3.05, 13.4 - y)
        if abs(lateral) > 5.05 or depth < -2. or depth > 7.05:
            return np.nan, np.nan, stamp, "outside_player_half"
        return lateral, depth, stamp, flag

    def stable_window(self, start, end):
        left, right = self.latest(start), self.latest(end)
        if left < 0 or max(start - self.frames[left], end - self.frames[right]) > 30:
            return False
        span = self.entries[left:right + 1]
        if any(entry[0] is None for entry in span) or np.any(np.diff(self.frames[left:right + 1]) > 30):
            return False
        return all(np.max(np.linalg.norm(a[2] - b[2], axis=1)) < 30 for a, b in zip(span, span[1:]))


def preceding_segment(row, previous):
    output = {"previous_interval_s": np.nan, "ground_interval_s": np.nan,
              "actor_distance_m": np.nan, "receiver_distance_m": np.nan, "segment_flag": "first_contact"}
    if previous is None or previous["rally_id"] != row["rally_id"]:
        return output
    output["previous_interval_s"] = (row["frame"] - previous["frame"]) / 30.
    same_actor = row["player"] == previous["player"]
    if same_actor != (row["side"] == previous["side"]):
        return output | {"segment_flag": "side_identity_conflict"}
    distances, durations = [], []
    for role, other in (("actor", "receiver"), ("receiver", "actor")):
        before = role if same_actor else other
        d = np.hypot(row[f"{role}_court_x"] - previous[f"{before}_court_x"],
                     row[f"{role}_court_y"] - previous[f"{before}_court_y"])
        dt = (row[f"{role}_ground_pose_frame"] - previous[f"{before}_ground_pose_frame"]) / 30.
        distances.append(d)
        durations.append(dt)
    if not np.isfinite(distances + durations).all():
        return output | {"segment_flag": "missing_position"}
    if not (.15 <= output["previous_interval_s"] <= 3.) or not all(.15 <= dt <= 3. for dt in durations):
        return output | {"segment_flag": "interval_outside_range"}
    if any(distance / dt > 8. for distance, dt in zip(distances, durations)):
        return output | {"segment_flag": "speed_outside_range"}
    return output | {"ground_interval_s": float(np.mean(durations)), "actor_distance_m": distances[0],
                     "receiver_distance_m": distances[1], "segment_flag": "observed"}

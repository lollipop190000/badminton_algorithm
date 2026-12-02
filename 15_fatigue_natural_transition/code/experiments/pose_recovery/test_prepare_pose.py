import unittest
import numpy as np

from prepare_pose import native_frame, rally_windows


class PoseInputTests(unittest.TestCase):
    def test_detected_side_and_pixel_aspect_do_not_depend_on_list_order(self):
        skeleton = np.tile([.25, .75, .7], (17, 1)).tolist()
        near = {"bbox": [5, 100, 35, 330], "keypoints": skeleton}
        far = {"bbox": [10, 40, 40, 150], "keypoints": skeleton}
        rows, flag = native_frame(1000, [near, far], 1280, 720)
        self.assertEqual(flag, "separated")
        self.assertEqual(rows[0][1:5], ("top", 180, 40, 110))
        self.assertEqual(rows[0][5:8], (320, 540, .7))
        self.assertEqual(rows, native_frame(1000, [far, near], 1280, 720)[0])
        far["bbox"][-1] = 315
        self.assertEqual(native_frame(1000, [far, near], 1280, 720), ([], "ambiguous_side"))

    def test_window_index_does_not_read_score_fields(self):
        record = {"games": {"game1": {"rallies": [{"start": 20, "end": 130}], "score_events": [{"winner": "unused"}]}}}
        self.assertEqual(rally_windows(record), {(20, 130): (1, 0)})


if __name__ == "__main__":
    unittest.main()

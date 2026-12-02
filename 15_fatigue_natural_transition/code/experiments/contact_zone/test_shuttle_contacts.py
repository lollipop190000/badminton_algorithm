import unittest

import numpy as np

from shuttle_contacts import contact_region


class ShuttleImpactRegionTests(unittest.TestCase):
    def test_rows_face_the_net_and_columns_follow_the_hitter(self):
        result = contact_region([-2, 0, 2, -2, 0, 2, -2, 0, 2], [6] * 3 + [3.4] * 3 + [.4] * 3)
        np.testing.assert_array_equal(result, np.arange(1, 10))

    def test_outside_or_missing_preserves_unknown_including_service_edges(self):
        result = contact_region([-3, 0, np.nan, 2.59, -2.59], [2, -1, 2, 6.7, 0])
        np.testing.assert_array_equal(result, [0, 0, 0, 3, 7])

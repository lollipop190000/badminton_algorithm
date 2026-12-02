import unittest

from external_bdb import FAMILIES, score_winner


def point(games, points, server):
    return {player: {"Score": g, "Point": p, "Status": "server" if player == server else "receiver"}
            for player, g, p in zip(("T1P1", "T2P1"), games, points, strict=True)}


class BadmintonDBLabelTests(unittest.TestCase):
    def test_verified_next_server_and_point_or_game_increment(self):
        current = point((0, 0), (12, 14), "T1P1")
        self.assertEqual(score_winner(current, point((0, 0), (12, 15), "T2P1")), "T2P1")
        self.assertIsNone(score_winner(current, point((0, 0), (12, 15), "T1P1")))
        self.assertEqual(score_winner(point((0, 0), (20, 18), "T1P1"),
                                      point((1, 0), (0, 0), "T1P1")), "T1P1")

    def test_ambiguous_score_or_untyped_fault_has_no_imputed_class(self):
        current = point((0, 0), (12, 14), "T1P1")
        self.assertIsNone(score_winner(current, None))
        self.assertIsNone(score_winner(current, point((0, 0), (13, 15), "T1P1")))
        self.assertNotIn("FAULT", FAMILIES)

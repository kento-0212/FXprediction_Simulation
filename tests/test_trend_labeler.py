import unittest

from trend_labeler import (
    BOTTOM,
    TOP,
    PricePoint,
    TurningPoint,
    build_trend_labels,
    find_turning_points,
    is_bottom,
    is_top,
)


class TrendLabelerTest(unittest.TestCase):
    def test_threshold_helpers(self):
        self.assertTrue(is_bottom(98.0, top_close=100.0, sp=1.0))
        self.assertFalse(is_bottom(99.6, top_close=100.0, sp=1.0))
        self.assertTrue(is_top(101.0, bottom_close=99.0, sp=1.0))
        self.assertFalse(is_top(99.5, bottom_close=99.0, sp=1.0))

    def test_find_turning_points_detects_bottoms_and_tops(self):
        points = [
            PricePoint("d0", 99.0),
            PricePoint("d1", 101.0),
            PricePoint("d2", 99.0),
            PricePoint("d3", 102.0),
            PricePoint("d4", 100.0),
            PricePoint("d5", 101.5),
            PricePoint("d6", 100.0),
        ]

        turns = find_turning_points(points, sp=1.0)

        self.assertEqual(
            [(turn.date, turn.kind) for turn in turns],
            [
                ("d1", TOP),
                ("d2", BOTTOM),
                ("d3", TOP),
                ("d4", BOTTOM),
                ("d5", TOP),
            ],
        )

    def test_build_trend_labels_expands_segments(self):
        points = [
            PricePoint("d0", 99.0),
            PricePoint("d1", 101.0),
            PricePoint("d2", 99.0),
            PricePoint("d3", 102.0),
        ]
        turns = [
            TurningPoint("d1", 101.0, TOP),
            TurningPoint("d2", 99.0, BOTTOM),
            TurningPoint("d3", 102.0, TOP),
        ]

        labels = build_trend_labels(points, turns)

        self.assertEqual(
            [(label.date, label.label) for label in labels],
            [
                ("d0", TOP),
                ("d1", BOTTOM),
                ("d2", TOP),
            ],
        )


if __name__ == "__main__":
    unittest.main()

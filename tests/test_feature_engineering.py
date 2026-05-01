import unittest

from feature_engineering import PricePoint, calculate_kairi_points, calculate_moving_averages


class IndatacreateTest(unittest.TestCase):
    def test_calculate_moving_averages(self):
        self.assertEqual(
            calculate_moving_averages([1.0, 2.0, 3.0, 4.0], span=2),
            [1.5, 2.5, 3.5],
        )

    def test_calculate_moving_averages_returns_empty_when_data_is_short(self):
        self.assertEqual(calculate_moving_averages([1.0, 2.0], span=3), [])

    def test_calculate_moving_averages_rejects_invalid_span(self):
        with self.assertRaises(ValueError):
            calculate_moving_averages([1.0, 2.0], span=0)

    def test_calculate_kairi_points_uses_trailing_average(self):
        points = [
            PricePoint("d0", 1.0),
            PricePoint("d1", 2.0),
            PricePoint("d2", 3.0),
            PricePoint("d3", 4.0),
            PricePoint("d4", 5.0),
        ]

        kairi_points = calculate_kairi_points(points, span=3)

        self.assertEqual([point.date for point in kairi_points], ["d2", "d3", "d4"])
        self.assertEqual(
            [point.rate for point in kairi_points],
            [
                3.0 / 2.0,
                4.0 / 3.0,
                5.0 / 4.0,
            ],
        )

    def test_calculate_kairi_points_returns_empty_when_data_is_short(self):
        points = [
            PricePoint("d0", 1.0),
            PricePoint("d1", 2.0),
        ]

        self.assertEqual(calculate_kairi_points(points, span=3), [])


if __name__ == "__main__":
    unittest.main()

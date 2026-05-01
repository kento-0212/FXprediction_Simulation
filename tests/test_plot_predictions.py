import unittest

import pandas as pd

from plot_predictions import (
    DOWNTREND_COLOR,
    UPTREND_COLOR,
    PlotData,
    PredictionPoint,
    PricePoint,
    build_line_segments,
    build_plot_data,
)


class PlotPredictionsTest(unittest.TestCase):
    def test_build_plot_data_aligns_prices_to_prediction_range(self):
        prices = [
            PricePoint("2020.01.01 00:00:00", 100.0),
            PricePoint("2020.01.01 00:30:00", 101.0),
            PricePoint("2020.01.01 01:00:00", 102.0),
            PricePoint("2020.01.01 01:30:00", 103.0),
        ]
        predictions = [
            PredictionPoint("2020.01.01 00:30:00", 0),
            PredictionPoint("2020.01.01 01:00:00", 1),
            PredictionPoint("2020.01.01 01:30:00", 1),
        ]

        plot_data = build_plot_data(prices, predictions)

        self.assertEqual(
            plot_data.dates,
            [
                pd.Timestamp("2020-01-01 00:30:00"),
                pd.Timestamp("2020-01-01 01:00:00"),
                pd.Timestamp("2020-01-01 01:30:00"),
            ],
        )
        self.assertEqual(plot_data.closes, [101.0, 102.0, 103.0])
        self.assertEqual(plot_data.labels, [0, 1])

    def test_build_line_segments_maps_labels_to_colors(self):
        plot_data = PlotData(
            dates=[
                pd.Timestamp("2020-01-01 00:00:00"),
                pd.Timestamp("2020-01-01 00:30:00"),
                pd.Timestamp("2020-01-01 01:00:00"),
            ],
            closes=[100.0, 101.0, 99.0],
            labels=[1, 0],
        )

        segments, colors = build_line_segments(plot_data)

        self.assertEqual(len(segments), 2)
        self.assertEqual(len(segments[0]), 2)
        self.assertEqual(colors, [UPTREND_COLOR, DOWNTREND_COLOR])

    def test_build_plot_data_rejects_unknown_prediction_dates(self):
        prices = [
            PricePoint("2020.01.01 00:00:00", 100.0),
            PricePoint("2020.01.01 00:30:00", 101.0),
        ]
        predictions = [PredictionPoint("2020.01.02 00:00:00", 1)]

        with self.assertRaises(ValueError):
            build_plot_data(prices, predictions)


if __name__ == "__main__":
    unittest.main()

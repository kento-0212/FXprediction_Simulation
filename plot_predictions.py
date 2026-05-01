"""
Plot FX close prices with model predictions overlaid as colored segments.

Blue segments represent predicted uptrends and red segments represent predicted
downtrends so the resulting image is easier to read than the original line-by-
line plotting script.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, cast

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

DEFAULT_MARKET_CSV_PATH = r"./Data/EURUSD_30 Mins_Ask_2015.07.14_2020.07.20.csv"
DEFAULT_PREDICTION_PATH = r"./yosoku.txt"
DEFAULT_OUTPUT_PATH = "yosoku.png"

UPTREND_LABEL = 1
DOWNTREND_LABEL = 0
UPTREND_COLOR = "#2563eb"
DOWNTREND_COLOR = "#dc2626"


@dataclass(frozen=True)
class PricePoint:
    date: str
    close: float


@dataclass(frozen=True)
class PredictionPoint:
    date: str
    label: int


@dataclass(frozen=True)
class PlotData:
    dates: list[pd.Timestamp]
    closes: list[float]
    labels: list[int]


LineSegment = list[tuple[float, float]]


def read_price_points(csv_path: str | Path) -> list[PricePoint]:
    file = pd.read_csv(csv_path, delimiter=",")
    rows = [_price_row_values(row) for row in file.itertuples(index=False)]
    return [PricePoint(date=date, close=close) for date, close in rows]


def _price_row_values(row: Any) -> tuple[str, float]:
    return str(row.Local_time), cast(float, row.Close)


def read_prediction_points(
    prediction_path: str | Path,
    skip_first_line: bool = True,
) -> list[PredictionPoint]:
    points = []
    with Path(prediction_path).open("r", encoding="utf-8") as input_file:
        if skip_first_line:
            next(input_file, None)
        for line in input_file:
            date, label = line.rstrip("\n").rstrip("\r").split(",", 1)
            points.append(PredictionPoint(date=date, label=int(float(label))))
    return points


def build_plot_data(
    price_points: Iterable[PricePoint],
    prediction_points: Iterable[PredictionPoint],
) -> PlotData:
    prices = list(price_points)
    predictions = list(prediction_points)
    if len(prices) < 2 or not predictions:
        return PlotData(dates=[], closes=[], labels=[])

    price_index_by_date = {point.date: index for index, point in enumerate(prices)}
    first_prediction_date = predictions[0].date
    last_prediction_date = predictions[-1].date
    if (
        first_prediction_date not in price_index_by_date
        or last_prediction_date not in price_index_by_date
    ):
        raise ValueError("Prediction dates do not align with the price series")

    start_index = price_index_by_date[first_prediction_date]
    end_index = price_index_by_date[last_prediction_date]
    selected_prices = prices[start_index : end_index + 1]
    selected_dates = [
        pd.to_datetime(point.date, format="%Y.%m.%d %H:%M:%S") for point in selected_prices
    ]
    selected_closes = [point.close for point in selected_prices]
    labels = [point.label for point in predictions[: max(len(selected_prices) - 1, 0)]]

    return PlotData(dates=selected_dates, closes=selected_closes, labels=labels)


def build_line_segments(plot_data: PlotData) -> tuple[list[LineSegment], list[str]]:
    if len(plot_data.dates) < 2:
        return [], []

    x_values = mdates.date2num(plot_data.dates)
    segments = [
        [
            (float(x_values[index]), plot_data.closes[index]),
            (float(x_values[index + 1]), plot_data.closes[index + 1]),
        ]
        for index in range(len(plot_data.dates) - 1)
    ]
    colors = [
        UPTREND_COLOR if label == UPTREND_LABEL else DOWNTREND_COLOR for label in plot_data.labels
    ]
    return segments, colors


def create_prediction_plot(plot_data: PlotData) -> Figure:
    figure, axis = plt.subplots(figsize=(16, 7), constrained_layout=True)
    axis = cast(Axes, axis)
    axis.set_facecolor("#f8fafc")
    figure.patch.set_facecolor("white")
    x_values = mdates.date2num(plot_data.dates) if plot_data.dates else np.array([])

    if plot_data.dates:
        axis.plot(x_values, plot_data.closes, color="#cbd5e1", linewidth=1.6, alpha=0.9, zorder=1)

    segments, colors = build_line_segments(plot_data)
    if len(segments) > 0:
        axis.add_collection(LineCollection(segments, colors=colors, linewidths=2.5, zorder=2))
        axis.set_xlim(float(x_values[0]), float(x_values[-1]))
        axis.set_ylim(min(plot_data.closes), max(plot_data.closes))

    axis.set_title("FX Price With Prediction Overlay")
    axis.set_xlabel("Date")
    axis.set_ylabel("Close")
    axis.grid(True, color="#e2e8f0", linewidth=0.8)
    axis.xaxis.set_major_locator(mdates.AutoDateLocator())
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    figure.autofmt_xdate(rotation=20)

    legend_handles = [
        Line2D([0], [0], color=UPTREND_COLOR, lw=3, label="Prediction: Up"),
        Line2D([0], [0], color=DOWNTREND_COLOR, lw=3, label="Prediction: Down"),
        Line2D([0], [0], color="#cbd5e1", lw=2, label="Price"),
    ]
    axis.legend(handles=legend_handles, loc="upper left")
    return figure


def save_prediction_plot(
    price_csv_path: str | Path,
    prediction_path: str | Path,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    skip_first_line: bool = True,
    show: bool = True,
) -> Path:
    plot_data = build_plot_data(
        read_price_points(price_csv_path),
        read_prediction_points(prediction_path, skip_first_line=skip_first_line),
    )
    figure = create_prediction_plot(plot_data)
    output = Path(output_path)
    figure.savefig(output, dpi=160)
    if show:
        plt.show()
    else:
        plt.close(figure)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot FX predictions on top of the price chart.")
    parser.add_argument("--market-csv", default=DEFAULT_MARKET_CSV_PATH)
    parser.add_argument("--predictions", default=DEFAULT_PREDICTION_PATH)
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH)
    parser.add_argument(
        "--no-skip-first-line",
        action="store_true",
        help="Read the prediction file from the first line instead of skipping a header.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save the figure without opening the interactive window.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = save_prediction_plot(
        price_csv_path=args.market_csv,
        prediction_path=args.predictions,
        output_path=args.output,
        skip_first_line=not args.no_skip_first_line,
        show=not args.no_show,
    )
    print(output)


if __name__ == "__main__":
    main()

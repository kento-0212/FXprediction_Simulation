"""
Create moving-average divergence data from FX close prices.

The generated kairiritsu.txt is used as the input feature data by
train_model.py. Each feature uses only prices that are known at the feature's
timestamp.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, cast

import pandas as pd

DEFAULT_INPUT_PATH = r"./Data/EURUSD_30 Mins_Ask_2015.07.14_2020.07.20.csv"
DEFAULT_SPAN = 60


@dataclass(frozen=True)
class PricePoint:
    date: str
    close: float


@dataclass(frozen=True)
class KairiPoint:
    date: str
    rate: float


def read_price_points(csv_path: str | Path) -> list[PricePoint]:
    """Read the Local_time and Close columns from a Dukascopy-style CSV."""
    file = pd.read_csv(csv_path, delimiter=",")
    return [_price_point_from_row(row) for row in file.itertuples(index=False)]


def _price_point_from_row(row: Any) -> PricePoint:
    return PricePoint(date=str(row.Local_time), close=cast(float, row.Close))


def calculate_moving_averages(closes: Iterable[float], span: int = DEFAULT_SPAN) -> list[float]:
    """Calculate trailing simple moving averages for the given span."""
    close_values = list(closes)
    if span <= 0:
        raise ValueError("span must be greater than 0")
    if len(close_values) < span:
        return []

    averages = []
    for index in range(len(close_values) - span + 1):
        averages.append(sum(close_values[index : index + span]) / span)
    return averages


def calculate_kairi_points(
    price_points: Iterable[PricePoint],
    span: int = DEFAULT_SPAN,
) -> list[KairiPoint]:
    """Calculate close / trailing moving-average values without future prices."""
    points = list(price_points)
    averages = calculate_moving_averages((point.close for point in points), span=span)
    if not averages:
        return []

    kairi_points = []
    for index in range(span - 1, len(points)):
        average_index = index - span + 1
        rate = points[index].close / averages[average_index]
        kairi_points.append(KairiPoint(date=points[index].date, rate=rate))
    return kairi_points


def write_kairi_points(
    kairi_points: Iterable[KairiPoint],
    output_path: str | Path = "kairiritsu.txt",
) -> None:
    with Path(output_path).open("w", encoding="utf-8") as output:
        for point in kairi_points:
            output.write(f"{point.date},{point.rate}\n")


def create_kairiritsu_output(
    csv_path: str | Path,
    output_path: str | Path = "kairiritsu.txt",
    span: int = DEFAULT_SPAN,
) -> list[KairiPoint]:
    price_points = read_price_points(csv_path)
    kairi_points = calculate_kairi_points(price_points, span=span)
    write_kairi_points(kairi_points, output_path)
    return kairi_points


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create kairiritsu.txt from FX CSV data.")
    parser.add_argument("csv_path", nargs="?", default=DEFAULT_INPUT_PATH)
    parser.add_argument("--span", type=int, default=DEFAULT_SPAN)
    parser.add_argument("--output", default="kairiritsu.txt")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    kairi_points = create_kairiritsu_output(
        csv_path=args.csv_path,
        output_path=args.output,
        span=args.span,
    )
    for point in kairi_points:
        print(point.rate)
    print(f"kairi points: {len(kairi_points)}")


if __name__ == "__main__":
    main()

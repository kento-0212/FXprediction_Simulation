"""
Create trend labels from FX close prices.

The script detects tops and bottoms using the same percentage threshold as the
original implementation, then expands those turning points into per-row trend
labels for machine learning.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

DEFAULT_INPUT_PATH = r"./Data/EURUSD_30 Mins_Ask_2015.07.14_2020.07.20.csv"
DEFAULT_SP = 1.0

BOTTOM = 0
TOP = 1


@dataclass(frozen=True)
class PricePoint:
    date: str
    close: float


@dataclass(frozen=True)
class TurningPoint:
    date: str
    close: float
    kind: int


@dataclass(frozen=True)
class TrendLabel:
    date: str
    label: int


def read_price_points(csv_path: str | Path) -> list[PricePoint]:
    """Read the Local_time and Close columns from a Dukascopy-style CSV."""
    file = pd.read_csv(csv_path, delimiter=",")
    return [_price_point_from_row(row) for row in file.itertuples(index=False)]


def _price_point_from_row(row: Any) -> PricePoint:
    return PricePoint(date=str(row.Local_time), close=float(row.Close))


def is_bottom(close: float, top_close: float, sp: float = DEFAULT_SP) -> bool:
    """Return True when close has fallen enough from the current top."""
    return close < top_close * (200 - sp) / (200 + sp)


def is_top(close: float, bottom_close: float, sp: float = DEFAULT_SP) -> bool:
    """Return True when close has risen enough from the current bottom."""
    return close > bottom_close * (200 + sp) / (200 - sp)


def find_turning_points(
    price_points: Iterable[PricePoint],
    sp: float = DEFAULT_SP,
) -> list[TurningPoint]:
    """Find tops and bottoms using the original turning-point threshold logic."""
    points = list(price_points)
    if not points:
        return []

    max_index = max(range(len(points)), key=lambda index: points[index].close)
    return _scan_before_global_top(points, max_index, sp) + _scan_after_global_top(
        points, max_index, sp
    )


def _scan_before_global_top(
    points: list[PricePoint],
    max_index: int,
    sp: float,
) -> list[TurningPoint]:
    result = [_turning_point(points[max_index], TOP)]
    top_close = points[max_index].close
    bottom_close = 0.0
    mode = TOP

    for index in range(max_index, -1, -1):
        point = points[index]

        if mode == TOP:
            if is_bottom(point.close, top_close, sp):
                bottom_close = point.close
                result.append(_turning_point(point, BOTTOM))
                mode = BOTTOM
            elif point.close >= top_close:
                top_close = point.close
                result[-1] = _turning_point(point, TOP)

        if mode == BOTTOM:
            if is_top(point.close, bottom_close, sp):
                top_close = point.close
                result.append(_turning_point(point, TOP))
                mode = TOP
            elif point.close <= bottom_close:
                bottom_close = point.close
                result[-1] = _turning_point(point, BOTTOM)

    return list(reversed(result[:-1]))


def _scan_after_global_top(
    points: list[PricePoint],
    max_index: int,
    sp: float,
) -> list[TurningPoint]:
    result: list[TurningPoint] = []
    top_close = points[max_index].close
    bottom_close = 0.0
    mode = TOP

    for index in range(max_index, len(points)):
        point = points[index]

        if mode == TOP:
            if is_bottom(point.close, top_close, sp):
                bottom_close = point.close
                result.append(_turning_point(point, BOTTOM))
                mode = BOTTOM
            elif point.close > top_close:
                top_close = point.close
                if result:
                    result[-1] = _turning_point(point, TOP)

        if mode == BOTTOM:
            if is_top(point.close, bottom_close, sp):
                top_close = point.close
                result.append(_turning_point(point, TOP))
                mode = TOP
            elif point.close < bottom_close:
                bottom_close = point.close
                result[-1] = _turning_point(point, BOTTOM)

    return result[:-1]


def _turning_point(point: PricePoint, kind: int) -> TurningPoint:
    return TurningPoint(date=point.date, close=point.close, kind=kind)


def build_trend_labels(
    price_points: Iterable[PricePoint],
    turning_points: Iterable[TurningPoint],
) -> list[TrendLabel]:
    """Expand turning points into one label for each date in a trend segment."""
    points = list(price_points)
    turns = list(turning_points)
    if not points or not turns:
        return []

    dates = [point.date for point in points]
    labels: list[TrendLabel] = []

    first_turn_index = dates.index(turns[0].date)
    for date in dates[:first_turn_index]:
        labels.append(TrendLabel(date=date, label=turns[0].kind))

    for before, after in zip(turns, turns[1:]):
        before_index = dates.index(before.date)
        after_index = dates.index(after.date)

        if before.kind < after.kind:
            label = TOP
        elif before.kind > after.kind:
            label = BOTTOM
        else:
            continue

        for date in dates[before_index:after_index]:
            labels.append(TrendLabel(date=date, label=label))

    return labels


def write_turning_points(
    turning_points: Iterable[TurningPoint],
    output_path: str | Path = "sp.txt",
) -> None:
    with Path(output_path).open("w", encoding="utf-8") as output:
        output.write("日付　天井と底\n")
        for point in turning_points:
            output.write(f"{point.date} {point.kind}\n")


def write_trend_labels(
    trend_labels: Iterable[TrendLabel],
    output_path: str | Path = "jyoushou.txt",
) -> None:
    with Path(output_path).open("w", encoding="utf-8") as output:
        for label in trend_labels:
            output.write(f"{label.date},{label.label}\n")


def create_trend_label_outputs(
    csv_path: str | Path,
    sp_output_path: str | Path = "sp.txt",
    trend_output_path: str | Path = "jyoushou.txt",
    sp: float = DEFAULT_SP,
) -> tuple[list[TurningPoint], list[TrendLabel]]:
    price_points = read_price_points(csv_path)
    turning_points = find_turning_points(price_points, sp=sp)
    trend_labels = build_trend_labels(price_points, turning_points)

    write_turning_points(turning_points, sp_output_path)
    write_trend_labels(trend_labels, trend_output_path)

    return turning_points, trend_labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create sp.txt and jyoushou.txt from FX CSV data.")
    parser.add_argument("csv_path", nargs="?", default=DEFAULT_INPUT_PATH)
    parser.add_argument("--sp", type=float, default=DEFAULT_SP)
    parser.add_argument("--sp-output", default="sp.txt")
    parser.add_argument("--trend-output", default="jyoushou.txt")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    turning_points, trend_labels = create_trend_label_outputs(
        csv_path=args.csv_path,
        sp_output_path=args.sp_output,
        trend_output_path=args.trend_output,
        sp=args.sp,
    )
    for label in trend_labels:
        print([label.date, label.label])
    print(f"turning points: {len(turning_points)}")
    print(f"trend labels: {len(trend_labels)}")


if __name__ == "__main__":
    main()

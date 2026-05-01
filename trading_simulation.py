"""
Simulate FX trading from prediction labels.

The simulation uses a long-only strategy that buys at the ask price, sells at
the bid price, sizes positions by margin and leverage, and exits either on a
bearish prediction shift or a stop-loss trigger. Signals are executed on a
later bar so the simulation does not trade at a price that was only known after
the signal was produced.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, cast

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

DEFAULT_ASK_CSV_PATH = r"./Data/EURUSD_30 Mins_Ask_2015.07.14_2020.07.20.csv"
DEFAULT_BID_CSV_PATH = r"./Data/EURUSD_30 Mins_Bid_2015.07.14_2020.07.20.csv"
DEFAULT_PREDICTION_PATH = r"./yosoku.txt"
DEFAULT_OUTPUT_PATH = "sale.png"


@dataclass(frozen=True)
class PredictionPoint:
    date: str
    label: int


@dataclass(frozen=True)
class PriceBar:
    date: str
    ask_open: float
    ask_high: float
    ask_low: float
    ask_close: float
    bid_open: float
    bid_high: float
    bid_low: float
    bid_close: float


@dataclass(frozen=True)
class Position:
    units: float
    entry_price: float
    entry_date: str
    entry_signal_date: str
    used_margin: float


@dataclass(frozen=True)
class Trade:
    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    units: float
    pnl: float
    reason: str
    entry_signal_date: str | None = None
    exit_signal_date: str | None = None
    commission: float = 0.0


@dataclass(frozen=True)
class EquityPoint:
    date: str
    equity: float


@dataclass(frozen=True)
class SimulationResult:
    final_funds: float
    trade_count: int
    trades: list[Trade]
    equity_curve: list[EquityPoint]


@dataclass(frozen=True)
class PendingOrder:
    kind: str
    signal_date: str
    execution_index: int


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


def read_price_frame(csv_path: str | Path) -> pd.DataFrame:
    file = pd.read_csv(csv_path, delimiter=",")
    return file[["Local_time", "Open", "High", "Low", "Close"]].copy()


def align_price_bars(
    ask_frame: pd.DataFrame,
    bid_frame: pd.DataFrame,
    predictions: Iterable[PredictionPoint],
) -> tuple[list[PriceBar], list[PredictionPoint]]:
    prediction_points = list(predictions)
    if not prediction_points:
        return [], []

    ask_rows = {str(row.Local_time): row for row in ask_frame.itertuples(index=False)}
    bid_rows = {str(row.Local_time): row for row in bid_frame.itertuples(index=False)}

    aligned_bars: list[PriceBar] = []
    aligned_predictions: list[PredictionPoint] = []
    for prediction in prediction_points:
        ask_row = ask_rows.get(prediction.date)
        bid_row = bid_rows.get(prediction.date)
        if ask_row is None or bid_row is None:
            continue
        aligned_bars.append(_price_bar_from_rows(prediction.date, ask_row, bid_row))
        aligned_predictions.append(prediction)

    return aligned_bars, aligned_predictions


def _price_bar_from_rows(date: str, ask_row: Any, bid_row: Any) -> PriceBar:
    return PriceBar(
        date=date,
        ask_open=cast(float, ask_row.Open),
        ask_high=cast(float, ask_row.High),
        ask_low=cast(float, ask_row.Low),
        ask_close=cast(float, ask_row.Close),
        bid_open=cast(float, bid_row.Open),
        bid_high=cast(float, bid_row.High),
        bid_low=cast(float, bid_row.Low),
        bid_close=cast(float, bid_row.Close),
    )


def bullish_ratio(labels: Iterable[int]) -> float:
    label_list = list(labels)
    if not label_list:
        return 0.0
    return sum(1 for label in label_list if label == 1) / len(label_list)


def simulate_long_strategy(
    price_bars: Iterable[PriceBar],
    predictions: Iterable[PredictionPoint],
    initial_funds: float = 100000.0,
    margin_fraction: float = 0.2,
    leverage: float = 25.0,
    signal_window: int = 12,
    entry_threshold: float = 0.5,
    exit_threshold: float = 0.5,
    stop_loss_pct: float = 0.05,
    execution_lag_bars: int = 1,
    slippage: float = 0.0,
    commission_per_trade: float = 0.0,
    commission_per_unit: float = 0.0,
    force_close_at_end: bool = True,
    margin_call_level: float | None = None,
) -> SimulationResult:
    bars = list(price_bars)
    prediction_points = list(predictions)
    if len(bars) != len(prediction_points):
        raise ValueError("Price bars and predictions must be aligned one-to-one")
    if signal_window <= 0:
        raise ValueError("signal_window must be greater than 0")
    if execution_lag_bars <= 0:
        raise ValueError("execution_lag_bars must be greater than 0")
    if slippage < 0:
        raise ValueError("slippage must be greater than or equal to 0")
    if commission_per_trade < 0:
        raise ValueError("commission_per_trade must be greater than or equal to 0")
    if commission_per_unit < 0:
        raise ValueError("commission_per_unit must be greater than or equal to 0")

    funds = initial_funds
    position: Position | None = None
    pending_order: PendingOrder | None = None
    trades: list[Trade] = []
    equity_curve: list[EquityPoint] = []
    recent_labels: list[int] = []

    for index, (bar, prediction) in enumerate(zip(bars, prediction_points)):
        if pending_order is not None and pending_order.execution_index == index:
            if pending_order.kind == "entry" and position is None:
                notional = funds * margin_fraction * leverage
                units = notional / bar.ask_open if bar.ask_open else 0.0
                commission = calculate_commission(
                    units,
                    commission_per_trade=commission_per_trade,
                    commission_per_unit=commission_per_unit,
                )
                if units > 0 and funds > commission:
                    entry_price = bar.ask_open + slippage
                    funds -= commission
                    position = Position(
                        units=units,
                        entry_price=entry_price,
                        entry_date=bar.date,
                        entry_signal_date=pending_order.signal_date,
                        used_margin=notional / leverage if leverage else notional,
                    )
            elif pending_order.kind == "exit" and position is not None:
                exit_price = bar.bid_open - slippage
                funds = close_position(
                    funds,
                    position,
                    exit_price,
                    bar.date,
                    "signal_exit",
                    trades,
                    exit_signal_date=pending_order.signal_date,
                    commission_per_trade=commission_per_trade,
                    commission_per_unit=commission_per_unit,
                )
                position = None
            pending_order = None

        stopped_this_bar = False
        if position is not None:
            stop_price = position.entry_price * (1 - stop_loss_pct)
            if bar.bid_low <= stop_price:
                execution_price = bar.bid_open if bar.bid_open <= stop_price else stop_price
                funds = close_position(
                    funds,
                    position,
                    execution_price - slippage,
                    bar.date,
                    "stop_loss",
                    trades,
                    exit_signal_date=bar.date,
                    commission_per_trade=commission_per_trade,
                    commission_per_unit=commission_per_unit,
                )
                position = None
                pending_order = None
                stopped_this_bar = True

        if position is not None and margin_call_level is not None:
            equity = funds + position.units * (bar.bid_close - position.entry_price)
            if position.used_margin > 0 and equity / position.used_margin <= margin_call_level:
                funds = close_position(
                    funds,
                    position,
                    bar.bid_close - slippage,
                    bar.date,
                    "margin_call",
                    trades,
                    exit_signal_date=bar.date,
                    commission_per_trade=commission_per_trade,
                    commission_per_unit=commission_per_unit,
                )
                position = None
                pending_order = None

        recent_labels.append(prediction.label)
        if len(recent_labels) > signal_window:
            recent_labels.pop(0)

        signal_strength = bullish_ratio(recent_labels)
        if pending_order is None and not stopped_this_bar and len(recent_labels) == signal_window:
            execution_index = index + execution_lag_bars
            if execution_index < len(bars):
                if position is None and signal_strength >= entry_threshold:
                    pending_order = PendingOrder(
                        kind="entry",
                        signal_date=bar.date,
                        execution_index=execution_index,
                    )
                elif position is not None and signal_strength < exit_threshold:
                    pending_order = PendingOrder(
                        kind="exit",
                        signal_date=bar.date,
                        execution_index=execution_index,
                    )

        equity = funds
        if position is not None:
            equity += position.units * (bar.bid_close - position.entry_price)
        equity_curve.append(EquityPoint(date=bar.date, equity=equity))

    if position is not None and bars and force_close_at_end:
        last_bar = bars[-1]
        funds = close_position(
            funds,
            position,
            last_bar.bid_close - slippage,
            last_bar.date,
            "end_of_data",
            trades,
            exit_signal_date=last_bar.date,
            commission_per_trade=commission_per_trade,
            commission_per_unit=commission_per_unit,
        )
        equity_curve[-1] = EquityPoint(date=last_bar.date, equity=funds)

    return SimulationResult(
        final_funds=funds,
        trade_count=len(trades),
        trades=trades,
        equity_curve=equity_curve,
    )


def calculate_commission(
    units: float,
    commission_per_trade: float = 0.0,
    commission_per_unit: float = 0.0,
) -> float:
    return commission_per_trade + units * commission_per_unit


def close_position(
    funds: float,
    position: Position,
    exit_price: float,
    exit_date: str,
    reason: str,
    trades: list[Trade],
    exit_signal_date: str | None,
    commission_per_trade: float = 0.0,
    commission_per_unit: float = 0.0,
) -> float:
    commission = calculate_commission(
        position.units,
        commission_per_trade=commission_per_trade,
        commission_per_unit=commission_per_unit,
    )
    pnl = position.units * (exit_price - position.entry_price) - commission
    funds += pnl
    trades.append(
        Trade(
            entry_date=position.entry_date,
            exit_date=exit_date,
            entry_price=position.entry_price,
            exit_price=exit_price,
            units=position.units,
            pnl=pnl,
            reason=reason,
            entry_signal_date=position.entry_signal_date,
            exit_signal_date=exit_signal_date,
            commission=commission,
        )
    )
    return funds


def create_equity_plot(simulation_result: SimulationResult) -> Figure:
    figure, axis = plt.subplots(figsize=(14, 6), constrained_layout=True)
    axis = cast(Axes, axis)
    dates = [
        pd.to_datetime(point.date, format="%Y.%m.%d %H:%M:%S")
        for point in simulation_result.equity_curve
    ]
    x_values = mdates.date2num(dates)
    equity = [point.equity for point in simulation_result.equity_curve]
    axis.plot(x_values, equity, color="#2563eb", linewidth=2)
    axis.xaxis_date()
    axis.set_title("Equity Curve")
    axis.set_xlabel("Date")
    axis.set_ylabel("Funds")
    axis.grid(True, color="#e2e8f0", linewidth=0.8)
    axis.text(
        0.02,
        0.96,
        f"final_funds: {simulation_result.final_funds:.2f}\n"
        f"trade_count: {simulation_result.trade_count}",
        transform=axis.transAxes,
        va="top",
        ha="left",
        fontsize=11,
        color="#0f172a",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "#cbd5e1",
            "alpha": 0.88,
        },
    )
    return figure


def run_simulation(
    ask_csv_path: str | Path,
    bid_csv_path: str | Path,
    prediction_path: str | Path,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    skip_first_line: bool = True,
    show: bool = True,
    initial_funds: float = 100000.0,
    margin_fraction: float = 0.2,
    leverage: float = 25.0,
    signal_window: int = 12,
    entry_threshold: float = 0.5,
    exit_threshold: float = 0.5,
    stop_loss_pct: float = 0.05,
    execution_lag_bars: int = 1,
    slippage: float = 0.0,
    commission_per_trade: float = 0.0,
    commission_per_unit: float = 0.0,
    force_close_at_end: bool = True,
    margin_call_level: float | None = None,
) -> SimulationResult:
    predictions = read_prediction_points(prediction_path, skip_first_line=skip_first_line)
    price_bars, aligned_predictions = align_price_bars(
        ask_frame=read_price_frame(ask_csv_path),
        bid_frame=read_price_frame(bid_csv_path),
        predictions=predictions,
    )
    result = simulate_long_strategy(
        price_bars=price_bars,
        predictions=aligned_predictions,
        initial_funds=initial_funds,
        margin_fraction=margin_fraction,
        leverage=leverage,
        signal_window=signal_window,
        entry_threshold=entry_threshold,
        exit_threshold=exit_threshold,
        stop_loss_pct=stop_loss_pct,
        execution_lag_bars=execution_lag_bars,
        slippage=slippage,
        commission_per_trade=commission_per_trade,
        commission_per_unit=commission_per_unit,
        force_close_at_end=force_close_at_end,
        margin_call_level=margin_call_level,
    )
    figure = create_equity_plot(result)
    figure.savefig(output_path, dpi=160)
    if show:
        plt.show()
    else:
        plt.close(figure)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulate FX trading from prediction labels.")
    parser.add_argument("--ask-csv", default=DEFAULT_ASK_CSV_PATH)
    parser.add_argument("--bid-csv", default=DEFAULT_BID_CSV_PATH)
    parser.add_argument("--predictions", default=DEFAULT_PREDICTION_PATH)
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--initial-funds", type=float, default=100000.0)
    parser.add_argument("--margin-fraction", type=float, default=0.2)
    parser.add_argument("--leverage", type=float, default=25.0)
    parser.add_argument("--signal-window", type=int, default=12)
    parser.add_argument("--entry-threshold", type=float, default=0.5)
    parser.add_argument("--exit-threshold", type=float, default=0.5)
    parser.add_argument("--stop-loss-pct", type=float, default=0.05)
    parser.add_argument("--execution-lag-bars", type=int, default=1)
    parser.add_argument("--slippage", type=float, default=0.0)
    parser.add_argument("--commission-per-trade", type=float, default=0.0)
    parser.add_argument("--commission-per-unit", type=float, default=0.0)
    parser.add_argument("--no-force-close-at-end", action="store_true")
    parser.add_argument("--margin-call-level", type=float, default=None)
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--no-skip-first-line", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_simulation(
        ask_csv_path=args.ask_csv,
        bid_csv_path=args.bid_csv,
        prediction_path=args.predictions,
        output_path=args.output,
        skip_first_line=not args.no_skip_first_line,
        show=not args.no_show,
        initial_funds=args.initial_funds,
        margin_fraction=args.margin_fraction,
        leverage=args.leverage,
        signal_window=args.signal_window,
        entry_threshold=args.entry_threshold,
        exit_threshold=args.exit_threshold,
        stop_loss_pct=args.stop_loss_pct,
        execution_lag_bars=args.execution_lag_bars,
        slippage=args.slippage,
        commission_per_trade=args.commission_per_trade,
        commission_per_unit=args.commission_per_unit,
        force_close_at_end=not args.no_force_close_at_end,
        margin_call_level=args.margin_call_level,
    )
    print(f"final_funds: {result.final_funds:.2f}")
    print(f"trade_count: {result.trade_count}")


if __name__ == "__main__":
    main()

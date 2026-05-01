import unittest

import pandas as pd

from trading_simulation import (
    EquityPoint,
    PredictionPoint,
    PriceBar,
    SimulationResult,
    align_price_bars,
    create_equity_plot,
    simulate_long_strategy,
)


class TradingSimulationTest(unittest.TestCase):
    def test_align_price_bars_keeps_only_matching_prediction_dates(self):
        ask = pd.DataFrame(
            [
                {"Local_time": "d0", "Open": 1.0, "High": 1.1, "Low": 0.9, "Close": 1.0},
                {"Local_time": "d1", "Open": 1.1, "High": 1.2, "Low": 1.0, "Close": 1.1},
            ]
        )
        bid = pd.DataFrame(
            [
                {"Local_time": "d0", "Open": 0.99, "High": 1.09, "Low": 0.89, "Close": 0.99},
                {"Local_time": "d1", "Open": 1.09, "High": 1.19, "Low": 0.99, "Close": 1.09},
            ]
        )
        predictions = [PredictionPoint("d1", 1), PredictionPoint("d2", 0)]

        bars, aligned_predictions = align_price_bars(ask, bid, predictions)

        self.assertEqual(len(bars), 1)
        self.assertEqual(bars[0].date, "d1")
        self.assertEqual(bars[0].ask_open, 1.1)
        self.assertEqual(bars[0].bid_open, 1.09)
        self.assertEqual(aligned_predictions, [PredictionPoint("d1", 1)])

    def test_simulate_long_strategy_executes_signals_on_next_bar_open(self):
        bars = [
            PriceBar("d0", 1.00, 1.01, 0.99, 1.00, 0.99, 1.00, 0.98, 0.99),
            PriceBar("d1", 1.10, 1.11, 1.08, 1.10, 1.09, 1.10, 1.08, 1.09),
            PriceBar("d2", 1.20, 1.21, 1.18, 1.20, 1.19, 1.20, 1.18, 1.19),
            PriceBar("d3", 1.16, 1.17, 1.14, 1.16, 1.15, 1.16, 1.14, 1.15),
        ]
        predictions = [
            PredictionPoint("d0", 1),
            PredictionPoint("d1", 1),
            PredictionPoint("d2", 0),
            PredictionPoint("d3", 0),
        ]

        result = simulate_long_strategy(
            bars,
            predictions,
            initial_funds=1000.0,
            margin_fraction=0.2,
            leverage=10.0,
            signal_window=2,
            entry_threshold=1.0,
            exit_threshold=0.75,
            stop_loss_pct=0.2,
        )

        self.assertEqual(result.trade_count, 1)
        trade = result.trades[0]
        self.assertEqual(trade.entry_signal_date, "d1")
        self.assertEqual(trade.entry_date, "d2")
        self.assertEqual(trade.exit_signal_date, "d2")
        self.assertEqual(trade.exit_date, "d3")
        self.assertEqual(trade.reason, "signal_exit")
        self.assertAlmostEqual(trade.units, 2000.0 / 1.20)
        self.assertAlmostEqual(trade.pnl, trade.units * (1.15 - 1.20))
        self.assertAlmostEqual(result.final_funds, 1000.0 + trade.pnl)

    def test_simulate_long_strategy_exits_on_stop_loss_with_gap_and_slippage(self):
        bars = [
            PriceBar("d0", 1.00, 1.01, 0.99, 1.00, 0.99, 1.00, 0.98, 0.99),
            PriceBar("d1", 1.00, 1.01, 0.99, 1.00, 0.99, 1.00, 0.98, 0.99),
            PriceBar("d2", 1.01, 1.02, 0.94, 1.01, 0.94, 1.00, 0.93, 0.97),
        ]
        predictions = [
            PredictionPoint("d0", 1),
            PredictionPoint("d1", 1),
            PredictionPoint("d2", 1),
        ]

        result = simulate_long_strategy(
            bars,
            predictions,
            initial_funds=1000.0,
            margin_fraction=0.2,
            leverage=10.0,
            signal_window=1,
            entry_threshold=1.0,
            exit_threshold=0.0,
            stop_loss_pct=0.05,
            slippage=0.01,
        )

        self.assertEqual(result.trade_count, 1)
        trade = result.trades[0]
        self.assertEqual(trade.reason, "stop_loss")
        self.assertEqual(trade.entry_date, "d1")
        self.assertEqual(trade.exit_date, "d2")
        self.assertAlmostEqual(trade.exit_price, 0.93)
        self.assertAlmostEqual(result.final_funds, 1000.0 + trade.pnl)

    def test_simulate_long_strategy_can_keep_position_open_at_end(self):
        bars = [
            PriceBar("d0", 1.00, 1.01, 0.99, 1.00, 0.99, 1.00, 0.98, 0.99),
            PriceBar("d1", 1.10, 1.11, 1.08, 1.10, 1.09, 1.10, 1.08, 1.09),
        ]
        predictions = [
            PredictionPoint("d0", 1),
            PredictionPoint("d1", 1),
        ]

        result = simulate_long_strategy(
            bars,
            predictions,
            initial_funds=1000.0,
            margin_fraction=0.2,
            leverage=10.0,
            signal_window=1,
            entry_threshold=1.0,
            exit_threshold=0.0,
            stop_loss_pct=0.2,
            force_close_at_end=False,
        )

        self.assertEqual(result.trade_count, 0)
        self.assertAlmostEqual(result.final_funds, 1000.0)
        self.assertAlmostEqual(
            result.equity_curve[-1].equity, 1000.0 + (2000.0 / 1.10) * (1.09 - 1.10)
        )

    def test_simulate_long_strategy_subtracts_entry_and_exit_costs(self):
        bars = [
            PriceBar("d0", 1.00, 1.01, 0.99, 1.00, 0.99, 1.00, 0.98, 0.99),
            PriceBar("d1", 1.10, 1.11, 1.08, 1.10, 1.09, 1.10, 1.08, 1.09),
            PriceBar("d2", 1.16, 1.17, 1.14, 1.16, 1.15, 1.16, 1.14, 1.15),
        ]
        predictions = [
            PredictionPoint("d0", 1),
            PredictionPoint("d1", 0),
            PredictionPoint("d2", 0),
        ]

        result = simulate_long_strategy(
            bars,
            predictions,
            initial_funds=1000.0,
            margin_fraction=0.2,
            leverage=10.0,
            signal_window=1,
            entry_threshold=1.0,
            exit_threshold=0.5,
            stop_loss_pct=0.2,
            commission_per_trade=2.0,
        )

        trade = result.trades[0]
        self.assertAlmostEqual(trade.commission, 2.0)
        self.assertAlmostEqual(trade.pnl, trade.units * (1.15 - 1.10) - 2.0)
        self.assertAlmostEqual(result.final_funds, 1000.0 - 2.0 + trade.pnl)

    def test_create_equity_plot_writes_summary_into_figure(self):
        result = SimulationResult(
            final_funds=1234.56,
            trade_count=7,
            trades=[],
            equity_curve=[
                EquityPoint("2020.01.01 00:00:00", 1000.0),
                EquityPoint("2020.01.01 00:30:00", 1234.56),
            ],
        )

        figure = create_equity_plot(result)

        texts = [text.get_text() for text in figure.axes[0].texts]
        self.assertIn("final_funds: 1234.56\ntrade_count: 7", texts)


if __name__ == "__main__":
    unittest.main()

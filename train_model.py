"""
Train an LSTM model that predicts trend labels from moving-average divergence.

The data preparation functions are intentionally independent from Keras so they
can be tested quickly without importing TensorFlow.
"""

from __future__ import annotations

import argparse
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, cast

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

DEFAULT_MARKET_CSV_PATH = r"./Data/EURUSD_30 Mins_Ask_2015.07.14_2020.07.20.csv"
DEFAULT_KAIRI_PATH = r"./kairiritsu.txt"
DEFAULT_LABEL_PATH = r"./jyoushou.txt"
DEFAULT_OUTPUT_PATH = "yosoku.txt"
DEFAULT_MAXLEN = 60
DEFAULT_BATCH_SIZE = 64


@dataclass(frozen=True)
class MarketData:
    dates: list[str]
    closes: list[float]


@dataclass(frozen=True)
class KairiData:
    dates: list[str]
    values: list[float]


@dataclass(frozen=True)
class LabelData:
    dates: list[str]
    labels: list[str]


@dataclass(frozen=True)
class AlignedData:
    market: MarketData
    kairi: KairiData
    labels: LabelData


@dataclass(frozen=True)
class Dataset:
    x: np.ndarray
    y: np.ndarray
    target_dates: list[str]


@dataclass(frozen=True)
class SplitDataset:
    x_train: np.ndarray
    x_validation: np.ndarray
    y_train: np.ndarray
    y_validation: np.ndarray
    validation_dates: list[str]


@dataclass(frozen=True)
class EvaluationResult:
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: np.ndarray


@dataclass(frozen=True)
class PredictionRunResult:
    labels: list[str]
    evaluation: EvaluationResult


def normalize_window(values: Iterable[float]) -> list[float]:
    value_list = list(values)
    if not value_list:
        return []

    min_value = min(value_list)
    max_value = max(value_list)
    width = max_value - min_value
    if width == 0:
        raise ValueError("Cannot normalize a window where all values are equal")

    return [(value - min_value) / width for value in value_list]


def read_market_data(csv_path: str | Path) -> MarketData:
    file = pd.read_csv(csv_path, delimiter=",")
    rows = [_market_row_values(row) for row in file.itertuples(index=False)]
    dates = [date for date, _ in rows]
    closes = [close for _, close in rows]
    return MarketData(dates=dates, closes=closes)


def _market_row_values(row: Any) -> tuple[str, float]:
    return str(row.Local_time), cast(float, row.Close)


def read_kairi_data(path: str | Path, skip_first_line: bool = True) -> KairiData:
    rows = _read_two_column_file(path, skip_first_line=skip_first_line)
    return KairiData(
        dates=[date for date, _ in rows],
        values=[float(value) for _, value in rows],
    )


def read_label_data(path: str | Path, skip_first_line: bool = True) -> LabelData:
    rows = _read_two_column_file(path, skip_first_line=skip_first_line)
    return LabelData(
        dates=[date for date, _ in rows],
        labels=[value for _, value in rows],
    )


def _read_two_column_file(path: str | Path, skip_first_line: bool) -> list[tuple[str, str]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as input_file:
        if skip_first_line:
            next(input_file, None)
        for line in input_file:
            date, value = line.rstrip("\n").rstrip("\r").split(",", 1)
            rows.append((date, value))
    return rows


def align_by_date(market: MarketData, kairi: KairiData, labels: LabelData) -> AlignedData:
    """Trim market, kairi, and label data to the same date range."""
    market_dates = list(market.dates)
    closes = list(market.closes)
    kairi_dates = list(kairi.dates)
    kairi_values = list(kairi.values)
    label_dates = list(labels.dates)
    label_values = list(labels.labels)

    if not market_dates or not kairi_dates or not label_dates:
        return AlignedData(
            market=MarketData(market_dates, closes),
            kairi=KairiData(kairi_dates, kairi_values),
            labels=LabelData(label_dates, label_values),
        )

    last_label_date = label_dates[-1]
    if last_label_date in market_dates:
        keep_until = market_dates.index(last_label_date) + 1
        del market_dates[keep_until:]
        del closes[keep_until:]

    if last_label_date in kairi_dates:
        keep_until = kairi_dates.index(last_label_date) + 1
        del kairi_dates[keep_until:]
        del kairi_values[keep_until:]

    if len(kairi_dates) > len(label_dates):
        first_label_date = label_dates[0]
        if first_label_date in market_dates:
            drop_until = market_dates.index(first_label_date)
            del market_dates[:drop_until]
            del closes[:drop_until]
        if first_label_date in kairi_dates:
            drop_until = kairi_dates.index(first_label_date)
            del kairi_dates[:drop_until]
            del kairi_values[:drop_until]
    else:
        first_kairi_date = kairi_dates[0]
        if first_kairi_date in market_dates:
            drop_until = market_dates.index(first_kairi_date)
            del market_dates[:drop_until]
            del closes[:drop_until]
        if first_kairi_date in label_dates:
            drop_until = label_dates.index(first_kairi_date)
            del label_dates[:drop_until]
            del label_values[:drop_until]

    return AlignedData(
        market=MarketData(market_dates, closes),
        kairi=KairiData(kairi_dates, kairi_values),
        labels=LabelData(label_dates, label_values),
    )


def build_dataset(aligned_data: AlignedData, maxlen: int = DEFAULT_MAXLEN) -> Dataset:
    if maxlen <= 0:
        raise ValueError("maxlen must be greater than 0")

    data = []
    targets = []
    target_dates = []
    kairi_values = aligned_data.kairi.values
    label_values = aligned_data.labels.labels
    label_dates = aligned_data.labels.dates

    for index in range(0, len(kairi_values) - maxlen):
        data.append(normalize_window(kairi_values[index : index + maxlen]))
        targets.append(float(label_values[index + maxlen]))
        target_dates.append(label_dates[index + maxlen])

    x = np.array(data, dtype=float).reshape(len(data), maxlen, 1)
    y = np.array(targets, dtype=float).reshape(len(data), 1)
    return Dataset(x=x, y=y, target_dates=target_dates)


def split_dataset(dataset: Dataset, train_ratio: float = 0.5) -> SplitDataset:
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1")

    train_size = int(len(dataset.x) * train_ratio)
    return SplitDataset(
        x_train=dataset.x[:train_size],
        x_validation=dataset.x[train_size:],
        y_train=dataset.y[:train_size],
        y_validation=dataset.y[train_size:],
        validation_dates=dataset.target_dates[train_size:],
    )


def build_lstm_model(maxlen: int, n_in: int, n_out: int, n_hidden: int = 60):
    from keras.layers import LSTM, Dense
    from keras.models import Sequential
    from keras.optimizers import Adam

    model = Sequential()
    model.add(
        LSTM(
            n_hidden,
            kernel_initializer="random_uniform",
            input_shape=(maxlen, n_in),
        )
    )
    model.add(Dense(n_hidden, activation="relu", kernel_initializer="random_uniform"))
    model.add(Dense(n_out, activation="sigmoid", kernel_initializer="random_uniform"))
    optimizer = Adam(learning_rate=0.001, beta_1=0.9, beta_2=0.999)
    model.compile(loss="binary_crossentropy", optimizer=optimizer, metrics=["accuracy"])
    return model


def build_training_callbacks(checkpoint_path: str | Path | None = None) -> list[Any]:
    from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-5,
        ),
    ]
    if checkpoint_path is not None:
        callbacks.append(
            ModelCheckpoint(
                filepath=str(checkpoint_path),
                monitor="val_loss",
                save_best_only=True,
                save_weights_only=True,
            )
        )
    return callbacks


def prediction_labels(predictions: Iterable[Iterable[float] | float]) -> list[str]:
    labels = []
    for prediction in predictions:
        value = np.asarray(prediction).item()
        labels.append("1" if value >= 0.5 else "0")
    return labels


def write_predictions(
    dates: Iterable[str],
    labels: Iterable[str],
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
) -> None:
    with Path(output_path).open("w", encoding="utf-8") as output:
        output.write("日付 上昇度\n")
        for date, label in zip(dates, labels):
            output.write(f"{date},{label}\n")


def evaluate_predictions(
    true_labels: Iterable[float | str | int],
    predicted_labels: Iterable[float | str | int],
) -> EvaluationResult:
    y_true = np.array([int(float(label)) for label in true_labels], dtype=int)
    y_pred = np.array([int(float(label)) for label in predicted_labels], dtype=int)
    return EvaluationResult(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        confusion_matrix=confusion_matrix(y_true, y_pred),
    )


def prepare_dataset(
    market_csv_path: str | Path,
    kairi_path: str | Path,
    label_path: str | Path,
    maxlen: int = DEFAULT_MAXLEN,
    skip_first_line: bool = True,
) -> Dataset:
    market = read_market_data(market_csv_path)
    kairi = read_kairi_data(kairi_path, skip_first_line=skip_first_line)
    labels = read_label_data(label_path, skip_first_line=skip_first_line)
    aligned_data = align_by_date(market, kairi, labels)
    return build_dataset(aligned_data, maxlen=maxlen)


def train_and_predict(
    market_csv_path: str | Path,
    kairi_path: str | Path,
    label_path: str | Path,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    maxlen: int = DEFAULT_MAXLEN,
    epochs: int = 100,
    batch_size: int = DEFAULT_BATCH_SIZE,
    train_ratio: float = 0.5,
    skip_first_line: bool = True,
) -> PredictionRunResult:
    dataset = prepare_dataset(
        market_csv_path=market_csv_path,
        kairi_path=kairi_path,
        label_path=label_path,
        maxlen=maxlen,
        skip_first_line=skip_first_line,
    )
    split = split_dataset(dataset, train_ratio=train_ratio)
    model = build_lstm_model(maxlen=maxlen, n_in=len(dataset.x[0][0]), n_out=len(dataset.y[0]))
    with tempfile.TemporaryDirectory() as checkpoint_dir:
        checkpoint_path = Path(checkpoint_dir) / "best.weights.h5"
        model.fit(
            split.x_train,
            split.y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_split=0.25,
            callbacks=build_training_callbacks(checkpoint_path),
        )
    labels = prediction_labels(model.predict(split.x_validation))
    write_predictions(split.validation_dates, labels, output_path=output_path)
    evaluation = evaluate_predictions(split.y_validation.flatten(), labels)
    return PredictionRunResult(labels=labels, evaluation=evaluation)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an LSTM model and create yosoku.txt.")
    parser.add_argument("--market-csv", default=DEFAULT_MARKET_CSV_PATH)
    parser.add_argument("--kairi", default=DEFAULT_KAIRI_PATH)
    parser.add_argument("--labels", default=DEFAULT_LABEL_PATH)
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--maxlen", type=int, default=DEFAULT_MAXLEN)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--train-ratio", type=float, default=0.5)
    parser.add_argument(
        "--no-skip-first-line",
        action="store_true",
        help="Read kairi and label files from the first line instead of skipping it.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = train_and_predict(
        market_csv_path=args.market_csv,
        kairi_path=args.kairi,
        label_path=args.labels,
        output_path=args.output,
        maxlen=args.maxlen,
        epochs=args.epochs,
        batch_size=args.batch_size,
        train_ratio=args.train_ratio,
        skip_first_line=not args.no_skip_first_line,
    )
    print(f"predictions: {len(result.labels)}")
    print(f"accuracy: {result.evaluation.accuracy:.4f}")
    print(f"precision: {result.evaluation.precision:.4f}")
    print(f"recall: {result.evaluation.recall:.4f}")
    print(f"f1: {result.evaluation.f1:.4f}")
    print("confusion_matrix:")
    print(result.evaluation.confusion_matrix)


if __name__ == "__main__":
    main()

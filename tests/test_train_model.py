import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import train_model
from train_model import (
    AlignedData,
    KairiData,
    LabelData,
    MarketData,
    align_by_date,
    build_dataset,
    build_lstm_model,
    build_training_callbacks,
    evaluate_predictions,
    normalize_window,
    prediction_labels,
    split_dataset,
)


class TrainModelTest(unittest.TestCase):
    def test_normalize_window(self):
        self.assertEqual(normalize_window([2.0, 4.0, 6.0]), [0.0, 0.5, 1.0])

    def test_normalize_window_rejects_flat_values(self):
        with self.assertRaises(ValueError):
            normalize_window([1.0, 1.0, 1.0])

    def test_align_by_date_trims_to_kairi_range_when_kairi_is_shorter(self):
        market = MarketData(
            dates=["d0", "d1", "d2", "d3", "d4", "d5"],
            closes=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        )
        kairi = KairiData(dates=["d2", "d3", "d4", "d5"], values=[2.0, 3.0, 4.0, 5.0])
        labels = LabelData(dates=["d1", "d2", "d3", "d4"], labels=["0", "1", "1", "0"])

        aligned = align_by_date(market, kairi, labels)

        self.assertEqual(aligned.market.dates, ["d2", "d3", "d4"])
        self.assertEqual(aligned.kairi.dates, ["d2", "d3", "d4"])
        self.assertEqual(aligned.labels.dates, ["d2", "d3", "d4"])
        self.assertEqual(aligned.labels.labels, ["1", "1", "0"])

    def test_build_dataset_creates_normalized_windows_and_next_labels(self):
        aligned = AlignedData(
            market=MarketData(dates=["d0", "d1", "d2", "d3"], closes=[0.0, 1.0, 2.0, 3.0]),
            kairi=KairiData(dates=["d0", "d1", "d2", "d3"], values=[1.0, 2.0, 3.0, 4.0]),
            labels=LabelData(dates=["d0", "d1", "d2", "d3"], labels=["0", "0", "1", "0"]),
        )

        dataset = build_dataset(aligned, maxlen=2)

        self.assertEqual(dataset.x.shape, (2, 2, 1))
        np.testing.assert_array_equal(
            dataset.x,
            np.array([[[0.0], [1.0]], [[0.0], [1.0]]]),
        )
        np.testing.assert_array_equal(dataset.y, np.array([[1.0], [0.0]]))
        self.assertEqual(dataset.y.dtype, float)
        self.assertEqual(dataset.target_dates, ["d2", "d3"])

    def test_split_dataset_preserves_order(self):
        aligned = AlignedData(
            market=MarketData(dates=["d0", "d1", "d2", "d3"], closes=[0.0, 1.0, 2.0, 3.0]),
            kairi=KairiData(dates=["d0", "d1", "d2", "d3"], values=[1.0, 2.0, 3.0, 4.0]),
            labels=LabelData(dates=["d0", "d1", "d2", "d3"], labels=["0", "0", "1", "0"]),
        )
        dataset = build_dataset(aligned, maxlen=2)

        split = split_dataset(dataset, train_ratio=0.5)

        self.assertEqual(split.x_train.shape, (1, 2, 1))
        self.assertEqual(split.x_validation.shape, (1, 2, 1))
        np.testing.assert_array_equal(split.y_train, np.array([[1.0]]))
        np.testing.assert_array_equal(split.y_validation, np.array([[0.0]]))
        self.assertEqual(split.validation_dates, ["d3"])

    def test_prediction_labels_thresholds_at_half(self):
        self.assertEqual(prediction_labels([[0.2], [0.5], [0.9]]), ["0", "1", "1"])

    def test_evaluate_predictions(self):
        result = evaluate_predictions([0.0, 1.0, 1.0, 0.0], ["0", "1", "0", "0"])

        self.assertEqual(result.accuracy, 0.75)
        self.assertEqual(result.precision, 1.0)
        self.assertEqual(result.recall, 0.5)
        self.assertEqual(result.f1, 2 / 3)
        np.testing.assert_array_equal(result.confusion_matrix, np.array([[2, 0], [1, 1]]))

    def test_build_lstm_model_uses_binary_classifier_settings(self):
        created_models = []

        class FakeSequential:
            def __init__(self):
                self.layers = []
                self.compile_kwargs = None
                created_models.append(self)

            def add(self, layer):
                self.layers.append(layer)

            def compile(self, **kwargs):
                self.compile_kwargs = kwargs

        class FakeLayer:
            def __init__(self, *args, **kwargs):
                self.args = args
                self.kwargs = kwargs

        class FakeAdam:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        self._install_fake_keras_modules(
            layers={"LSTM": FakeLayer, "Dense": FakeLayer},
            models={"Sequential": FakeSequential},
            optimizers={"Adam": FakeAdam},
        )

        model = build_lstm_model(maxlen=60, n_in=1, n_out=1)

        self.assertIs(model, created_models[0])
        self.assertEqual(model.compile_kwargs["loss"], "binary_crossentropy")
        self.assertEqual(model.compile_kwargs["metrics"], ["accuracy"])
        self.assertEqual(len(model.layers), 3)
        self.assertEqual(model.layers[1].kwargs["activation"], "relu")
        self.assertEqual(model.layers[2].kwargs["activation"], "sigmoid")

    def test_build_training_callbacks_monitors_validation_loss(self):
        class FakeCallback:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        self._install_fake_keras_modules(
            callbacks={
                "EarlyStopping": FakeCallback,
                "ModelCheckpoint": FakeCallback,
                "ReduceLROnPlateau": FakeCallback,
            },
        )

        callbacks = build_training_callbacks("best.weights.h5")

        self.assertEqual(len(callbacks), 3)
        self.assertEqual(
            callbacks[0].kwargs,
            {"monitor": "val_loss", "patience": 10, "restore_best_weights": True},
        )
        self.assertEqual(
            callbacks[1].kwargs,
            {"monitor": "val_loss", "factor": 0.5, "patience": 5, "min_lr": 1e-5},
        )
        self.assertEqual(
            callbacks[2].kwargs,
            {
                "filepath": "best.weights.h5",
                "monitor": "val_loss",
                "save_best_only": True,
                "save_weights_only": True,
            },
        )

    def test_train_and_predict_uses_smaller_default_batch_size_and_callbacks(self):
        dataset = train_model.Dataset(
            x=np.array([[[0.0]], [[1.0]], [[0.0]], [[1.0]]]),
            y=np.array([[0.0], [1.0], [0.0], [1.0]]),
            target_dates=["d0", "d1", "d2", "d3"],
        )

        class FakeModel:
            def __init__(self):
                self.fit_kwargs = None

            def fit(self, *_args, **kwargs):
                self.fit_kwargs = kwargs

            def predict(self, x):
                return np.full((len(x), 1), 0.6)

        model = FakeModel()
        callbacks = [object(), object()]

        with (
            patch("train_model.prepare_dataset", return_value=dataset),
            patch("train_model.build_lstm_model", return_value=model),
            patch("train_model.build_training_callbacks", return_value=callbacks) as build_callbacks,
            patch("train_model.write_predictions"),
        ):
            train_model.train_and_predict("market.csv", "kairi.txt", "labels.txt")

        self.assertEqual(model.fit_kwargs["batch_size"], 64)
        self.assertEqual(model.fit_kwargs["validation_split"], 0.25)
        self.assertIs(model.fit_kwargs["callbacks"], callbacks)
        self.assertEqual(build_callbacks.call_count, 1)
        self.assertEqual(build_callbacks.call_args.args[0].name, "best.weights.h5")

    def _install_fake_keras_modules(self, **submodules):
        import sys

        original_modules = {
            name: sys.modules.get(name)
            for name in [
                "keras",
                "keras.callbacks",
                "keras.layers",
                "keras.models",
                "keras.optimizers",
            ]
        }

        keras_module = ModuleType("keras")
        sys.modules["keras"] = keras_module
        for submodule_name, attributes in submodules.items():
            module_name = f"keras.{submodule_name}"
            module = ModuleType(module_name)
            for attribute_name, value in attributes.items():
                setattr(module, attribute_name, value)
            setattr(keras_module, submodule_name, module)
            sys.modules[module_name] = module

        def restore_modules():
            for name, module in original_modules.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module

        self.addCleanup(restore_modules)


if __name__ == "__main__":
    unittest.main()

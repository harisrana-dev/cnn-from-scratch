"""Tests for the Phase 4 mini-batch SGD training pipeline.

Every test runs on small synthetic arrays or a tiny 6x6 model: the full
Fashion-MNIST experiment is executed by ``python -m
cnn_scratch.models.training``, never by the unit suite.
"""

from __future__ import annotations

import numpy as np
import pytest

from cnn_scratch.models.scratch_cnn import ScratchCNN
from cnn_scratch.models.training import (
    accuracy,
    build_model,
    evaluate,
    iterate_minibatches,
    load_checkpoint,
    load_history,
    one_hot,
    save_checkpoint,
    split_validation,
    sgd_update,
    train,
    train_epoch,
)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
def make_tiny_model(seed: int = 0) -> ScratchCNN:
    """Conv(1, 3x3) -> ReLU -> Pool(2) -> Flatten(4) -> Dense(2) -> Softmax."""
    spec = [
        {"type": "conv2d", "kernel_size": 3, "channels": 1, "filters": 1,
         "use_bias": True},
        {"type": "relu"},
        {"type": "maxpool2d", "pool_size": 2, "stride": 2},
        {"type": "flatten"},
        {"type": "dense", "inputs": 4, "units": 2, "use_bias": True},
        {"type": "softmax"},
    ]
    return ScratchCNN(spec, seed=seed)


def tiny_data(n: int = 12, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 6, 6, 1)).astype(np.float64)
    y = rng.integers(0, 2, size=n).astype(np.int64)
    return x, y


def tiny_config(**overrides) -> dict:
    config = {
        "batch_size": 4,
        "initial_epochs": 2,
        "learning_rate": 0.1,
        "random_seed": 7,
        "optimizer": "SGD",
        "loss": "categorical_crossentropy",
        "loss_reduction": "mean",
        "test_samples_total": 0,
    }
    config.update(overrides)
    return config


# --------------------------------------------------------------------------- #
# 1. SGD updates all four parameter arrays
# --------------------------------------------------------------------------- #
def test_sgd_update_applies_to_all_four_parameters():
    model = make_tiny_model()
    grads = {
        "W1": np.full_like(model.conv.W, 0.5),
        "b1": np.full_like(model.conv.b, -0.25),
        "W2": np.full_like(model.dense.W, 2.0),
        "b2": np.full_like(model.dense.b, 0.125),
    }
    before = [parameter.copy() for parameter in model.parameters()]
    # parameters() order: conv.W, conv.b, dense.W, dense.b
    assert len(before) == 4

    sgd_update(model, grads, learning_rate=0.1)

    for original, parameter, gradient in zip(
        before,
        model.parameters(),
        [grads["W1"], grads["b1"], grads["W2"], grads["b2"]],
    ):
        np.testing.assert_allclose(parameter, original - 0.1 * gradient)


# --------------------------------------------------------------------------- #
# 2. Parameters change after one training batch
# --------------------------------------------------------------------------- #
def test_parameters_change_after_one_training_batch():
    model = make_tiny_model(seed=2)
    x, y = tiny_data(8, seed=3)
    before = [parameter.copy() for parameter in model.parameters()]

    train_epoch(
        model, x, one_hot(y, num_classes=2),
        batch_size=8, learning_rate=0.1,
        rng=np.random.default_rng(0),
    )

    for original, parameter in zip(before, model.parameters()):
        assert not np.array_equal(original, parameter), (
            "every trainable parameter must change after one SGD batch"
        )


# --------------------------------------------------------------------------- #
# 3. Mini-batch iteration keeps the final incomplete batch
# --------------------------------------------------------------------------- #
def test_iterate_minibatches_keeps_final_partial_batch():
    x = np.arange(20, dtype=np.float64).reshape(20, 1)
    y = np.arange(20, dtype=np.int64)

    batches = list(iterate_minibatches(x, y, 6, np.random.default_rng(0)))
    sizes = [batch[0].shape[0] for batch in batches]
    assert sizes == [6, 6, 6, 2]

    seen = np.concatenate([batch[0].ravel() for batch in batches])
    np.testing.assert_array_equal(np.sort(seen), np.arange(20))


# --------------------------------------------------------------------------- #
# 4. Epoch metrics aggregate as sample-weighted means
# --------------------------------------------------------------------------- #
def test_epoch_loss_is_sample_weighted():
    model = make_tiny_model(seed=4)
    x, y = tiny_data(10, seed=5)
    y_hot = one_hot(y, num_classes=2)

    # Uneven batches (4, 4, 2) must give the same mean as batch sizes that
    # divide evenly: an unweighted average of batch means would not.
    loss_uneven, acc_uneven = evaluate(model, x, y_hot, batch_size=4)
    loss_single, acc_single = evaluate(model, x, y_hot, batch_size=1)
    loss_full, acc_full = evaluate(model, x, y_hot, batch_size=10)

    assert loss_uneven == pytest.approx(loss_single, rel=1e-12)
    assert loss_uneven == pytest.approx(loss_full, rel=1e-12)
    assert acc_uneven == acc_single == acc_full


# --------------------------------------------------------------------------- #
# 5. Accuracy calculation
# --------------------------------------------------------------------------- #
def test_accuracy_calculation():
    probs = np.array(
        [[0.9, 0.1],   # predicts 0, true 0 -> correct
         [0.2, 0.8],   # predicts 1, true 0 -> wrong
         [0.6, 0.4]],  # predicts 0, true 1 -> wrong
        dtype=np.float64,
    )
    y_onehot = one_hot(np.array([0, 0, 1]))
    assert accuracy(probs, y_onehot) == pytest.approx(1.0 / 3.0)
    # Integer labels give the same answer.
    assert accuracy(probs, np.array([0, 0, 1])) == pytest.approx(1.0 / 3.0)
    # Perfect predictions: every argmax matches.
    assert accuracy(probs, np.array([0, 1, 0])) == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# 6. Validation/evaluation never updates parameters
# --------------------------------------------------------------------------- #
def test_evaluate_does_not_update_parameters():
    model = make_tiny_model(seed=6)
    x, y = tiny_data(10, seed=7)
    before = [parameter.copy() for parameter in model.parameters()]

    evaluate(model, x, one_hot(y, num_classes=2), batch_size=4)

    for original, parameter in zip(before, model.parameters()):
        np.testing.assert_array_equal(original, parameter)


# --------------------------------------------------------------------------- #
# 7. Training history serialization
# --------------------------------------------------------------------------- #
def test_training_history_serialization(tmp_path):
    model = make_tiny_model(seed=8)
    x, y = tiny_data(16, seed=9)
    history_path = tmp_path / "history.json"
    checkpoint_path = tmp_path / "best.npz"

    history = train(
        model, tiny_config(initial_epochs=1),
        x_train=x[:10], y_train=y[:10],
        x_val=x[10:], y_val=y[10:],
        history_path=history_path,
        checkpoint_path=checkpoint_path,
        verbose=False,
    )

    loaded = load_history(history_path)
    assert loaded == history

    record = loaded["epochs"][0]
    for key in (
        "epoch", "train_loss", "train_accuracy",
        "val_loss", "val_accuracy", "duration_seconds", "learning_rate",
    ):
        assert key in record
    assert isinstance(record["duration_seconds"], float)
    assert loaded["metadata"]["random_seed"] == 7
    assert loaded["metadata"]["splits"]["train_samples"] == 10
    assert loaded["metadata"]["splits"]["validation_samples"] == 6
    assert loaded["best"]["epoch"] == 1


# --------------------------------------------------------------------------- #
# 8. Checkpoint save/load consistency
# --------------------------------------------------------------------------- #
def test_checkpoint_save_load_roundtrip(tmp_path):
    model = make_tiny_model(seed=10)
    original = [parameter.copy() for parameter in model.parameters()]
    path = save_checkpoint(
        tmp_path / "best.npz", model,
        epoch=3, val_loss=0.5, val_accuracy=0.75,
        metadata={"random_seed": 42},
    )

    for parameter in model.parameters():
        parameter += 10.0

    info = load_checkpoint(path, model)
    for expected, parameter in zip(original, model.parameters()):
        np.testing.assert_array_equal(expected, parameter)

    assert info["epoch"] == 3
    assert info["val_loss"] == pytest.approx(0.5)
    assert info["val_accuracy"] == pytest.approx(0.75)
    assert info["metadata"] == {"random_seed": 42}

    # The archive must load without pickle.
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) >= {"conv_W", "conv_b", "dense_W", "dense_b"}


# --------------------------------------------------------------------------- #
# 9. Best-validation checkpoint selection
# --------------------------------------------------------------------------- #
def test_best_checkpoint_selection(tmp_path):
    model = make_tiny_model(seed=11)
    x, y = tiny_data(16, seed=12)

    history = train(
        model, tiny_config(initial_epochs=3, learning_rate=0.05),
        x_train=x[:10], y_train=y[:10],
        x_val=x[10:], y_val=y[10:],
        history_path=tmp_path / "history.json",
        checkpoint_path=tmp_path / "best.npz",
        verbose=False,
    )

    val_losses = [record["val_loss"] for record in history["epochs"]]
    best_epoch = int(np.argmin(val_losses)) + 1

    assert history["best"]["epoch"] == best_epoch
    assert history["best"]["val_loss"] == pytest.approx(min(val_losses))

    info = load_checkpoint(tmp_path / "best.npz", model)
    assert info["epoch"] == best_epoch
    assert info["val_loss"] == pytest.approx(min(val_losses))


# --------------------------------------------------------------------------- #
# 10. Deterministic shuffling and runs with the same seed
# --------------------------------------------------------------------------- #
def test_deterministic_shuffle_with_same_seed():
    x, y = tiny_data(20, seed=13)

    first = [
        batch[0].copy()
        for batch in iterate_minibatches(x, y, 5, np.random.default_rng(42))
    ]
    second = [
        batch[0].copy()
        for batch in iterate_minibatches(x, y, 5, np.random.default_rng(42))
    ]
    assert len(first) == len(second)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)


def test_same_seed_reproduces_identical_training_run(tmp_path):
    x, y = tiny_data(16, seed=14)
    config = tiny_config(initial_epochs=2)

    history_a = train(
        make_tiny_model(seed=0), config,
        x_train=x[:10], y_train=y[:10],
        x_val=x[10:], y_val=y[10:],
        history_path=tmp_path / "a.json",
        checkpoint_path=tmp_path / "a.npz",
        verbose=False,
    )
    history_b = train(
        make_tiny_model(seed=0), config,
        x_train=x[:10], y_train=y[:10],
        x_val=x[10:], y_val=y[10:],
        history_path=tmp_path / "b.json",
        checkpoint_path=tmp_path / "b.npz",
        verbose=False,
    )

    for record_a, record_b in zip(history_a["epochs"], history_b["epochs"]):
        assert record_a["train_loss"] == record_b["train_loss"]
        assert record_a["val_loss"] == record_b["val_loss"]
        assert record_a["train_accuracy"] == record_b["train_accuracy"]
        assert record_a["val_accuracy"] == record_b["val_accuracy"]


# --------------------------------------------------------------------------- #
# Supporting pieces: one-hot encoding and the validation split
# --------------------------------------------------------------------------- #
def test_one_hot_encoding():
    encoded = one_hot(np.array([0, 3, 9]))
    assert encoded.shape == (3, 10)
    assert encoded.dtype == np.float64
    np.testing.assert_array_equal(encoded.sum(axis=1), np.ones(3))
    np.testing.assert_array_equal(encoded.argmax(axis=1), [0, 3, 9])

    with pytest.raises(ValueError, match="class IDs"):
        one_hot(np.array([0, 10]))


def test_split_validation_is_stratified_and_deterministic():
    # 50 samples per class for all 10 classes.
    y = np.repeat(np.arange(10), 50)
    x = np.arange(500, dtype=np.float64).reshape(500, 1)

    x_tr_a, y_tr_a, x_va_a, y_va_a = split_validation(x, y, 10, seed=42)
    x_tr_b, y_tr_b, x_va_b, y_va_b = split_validation(x, y, 10, seed=42)

    np.testing.assert_array_equal(x_va_a, x_va_b)
    np.testing.assert_array_equal(x_tr_a, x_tr_b)

    # Stratified: exactly 10 validation and 40 training samples per class.
    np.testing.assert_array_equal(np.bincount(y_va_a, minlength=10), np.full(10, 10))
    np.testing.assert_array_equal(np.bincount(y_tr_a, minlength=10), np.full(10, 40))

    # The splits are disjoint and together cover the original set.
    train_ids = set(x_tr_a.ravel().tolist())
    val_ids = set(x_va_a.ravel().tolist())
    assert train_ids.isdisjoint(val_ids)
    assert train_ids | val_ids == set(range(500))


# --------------------------------------------------------------------------- #
# Integration: the builder produces the frozen 13,610-parameter model
# --------------------------------------------------------------------------- #
def test_build_model_matches_frozen_architecture():
    model = build_model()
    assert sum(parameter.size for parameter in model.parameters()) == 13610

    x = np.zeros((2, 28, 28, 1), dtype=np.float64)
    probs, loss = model.forward(x, one_hot(np.zeros(2, dtype=np.int64)))
    assert probs.shape == (2, 10)
    assert np.isfinite(loss)

"""Mini-batch SGD training for the NumPy scratch CNN (Phase 4).

This module orchestrates the forward and backward passes that
``ScratchCNN`` already provides and adds the pieces a training run needs:

* a deterministic, stratified validation split carved out of the **training
  set only** (the test set is never touched until the final evaluation);
* a mini-batch iterator that shuffles the training indices every epoch with
  a seeded RNG and keeps the final incomplete batch;
* the SGD update ``W -= learning_rate * dW`` applied to all four trainable
  arrays *after* ``ScratchCNN.backward`` has produced them;
* epoch metrics (mean categorical cross-entropy and accuracy) aggregated as
  sample-weighted means, so a small final batch cannot skew the epoch;
* evaluation, which only runs ``forward`` and therefore never changes a
  parameter;
* a machine-readable JSON training history and a best-validation-loss
  ``.npz`` checkpoint loaded with ``allow_pickle=False``.

Everything here is pure NumPy: no TensorFlow, Keras, PyTorch or autograd
framework is used anywhere in this module.

Run a full training experiment with::

    python -m cnn_scratch.models.training
"""

from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np

from cnn_scratch.data.dataset_utils import (
    NUM_CLASSES,
    PROJECT_ROOT,
    load_dataset,
    load_experiment_config,
)
from cnn_scratch.models.architecture import (
    architecture_spec,
    describe_architecture,
)
from cnn_scratch.models.scratch_cnn import ScratchCNN

#: Generated artefacts live with the other measured outputs of the project.
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
DEFAULT_HISTORY_PATH = METRICS_DIR / "scratch_cnn_history.json"
DEFAULT_CHECKPOINT_PATH = METRICS_DIR / "scratch_cnn_best.npz"


# --------------------------------------------------------------------------- #
# Labels and splits
# --------------------------------------------------------------------------- #
def one_hot(labels: np.ndarray, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Convert integer class IDs ``(n,)`` to one-hot rows ``(n, num_classes)``.

    Args:
        labels: Integer class IDs.
        num_classes: Number of classes (10 for Fashion-MNIST).

    Returns:
        Float64 one-hot matrix.

    Raises:
        ValueError: If any label is outside ``[0, num_classes)``.
    """
    labels = np.asarray(labels).ravel().astype(np.int64, copy=False)
    if labels.size and (labels.min() < 0 or labels.max() >= num_classes):
        raise ValueError(
            f"labels must be class IDs in [0, {num_classes}), "
            f"got [{labels.min()}, {labels.max()}]"
        )
    encoded = np.zeros((labels.size, num_classes), dtype=np.float64)
    encoded[np.arange(labels.size), labels] = 1.0
    return encoded


def split_validation(
    x: np.ndarray,
    y: np.ndarray,
    samples_per_class: int,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Carry out a deterministic stratified validation split.

    The split only ever sees the array it is given (the training set); the
    test set is untouched.  Each class contributes exactly
    ``samples_per_class`` validation examples, drawn without replacement
    with a seeded RNG, so repeated calls with the same seed return the same
    split.

    Returns:
        ``(x_train, y_train, x_val, y_val)`` with integer labels.
    """
    if samples_per_class <= 0:
        raise ValueError(f"samples_per_class must be positive, got {samples_per_class}")
    y = np.asarray(y).ravel()
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"x and y disagree on sample count: {x.shape[0]} vs {y.shape[0]}")

    rng = np.random.default_rng(seed)
    validation_parts: list[np.ndarray] = []
    for class_id in range(NUM_CLASSES):
        class_indices = np.flatnonzero(y == class_id)
        if class_indices.size < samples_per_class:
            raise ValueError(
                f"class {class_id} has {class_indices.size} samples, "
                f"need {samples_per_class} for the validation split"
            )
        validation_parts.append(rng.permutation(class_indices)[:samples_per_class])

    validation_indices = np.sort(np.concatenate(validation_parts))
    train_mask = np.ones(y.shape[0], dtype=bool)
    train_mask[validation_indices] = False
    train_indices = np.flatnonzero(train_mask)
    return (
        x[train_indices], y[train_indices],
        x[validation_indices], y[validation_indices],
    )


# --------------------------------------------------------------------------- #
# Mini-batches, metrics and evaluation
# --------------------------------------------------------------------------- #
def iterate_minibatches(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield shuffled mini-batches, preserving the final incomplete batch.

    The training indices are permuted with ``rng`` on every call (one call
    per epoch), and batches are ``batch_size`` long except possibly the
    last, which keeps whatever remainder remains.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"x and y disagree on sample count: {x.shape[0]} vs {y.shape[0]}")
    order = rng.permutation(x.shape[0])
    for start in range(0, x.shape[0], batch_size):
        indices = order[start : start + batch_size]
        yield x[indices], y[indices]


def accuracy(probs: np.ndarray, y: np.ndarray) -> float:
    """Classification accuracy of predictions against one-hot or integer labels."""
    probs = np.asarray(probs)
    y = np.asarray(y)
    if y.ndim == 1:
        true_labels = y.astype(np.int64, copy=False)
    else:
        true_labels = y.argmax(axis=1)
    if probs.shape[0] != true_labels.shape[0]:
        raise ValueError("probs and y must have the same number of samples")
    return float(np.mean(probs.argmax(axis=1) == true_labels))


def evaluate(
    model: ScratchCNN,
    x: np.ndarray,
    y: np.ndarray,
    *,
    batch_size: int = 256,
) -> tuple[float, float]:
    """Mean loss and accuracy of ``model`` on ``(x, y)`` without any update.

    Only ``forward`` runs, so no parameter is read-modified-written: the
    weights before and after this call are identical.  The loss is the
    sample-weighted mean over batches of possibly different sizes.

    Args:
        model: The scratch model.
        x: Inputs ``(n, ...)``.
        y: One-hot targets ``(n, num_classes)``.
        batch_size: Evaluation batch size (does not affect the result).

    Returns:
        ``(mean_loss, accuracy)``.
    """
    if x.shape[0] == 0:
        raise ValueError("cannot evaluate on an empty dataset")
    total_loss = 0.0
    correct = 0
    for start in range(0, x.shape[0], batch_size):
        x_batch = x[start : start + batch_size]
        y_batch = y[start : start + batch_size]
        probs, loss = model.forward(x_batch, y_batch)
        total_loss += loss * x_batch.shape[0]
        correct += int(np.sum(probs.argmax(axis=1) == y_batch.argmax(axis=1)))
    return total_loss / x.shape[0], correct / x.shape[0]


# --------------------------------------------------------------------------- #
# SGD
# --------------------------------------------------------------------------- #
def sgd_update(
    model: ScratchCNN,
    grads: Mapping[str, np.ndarray],
    learning_rate: float,
) -> None:
    """Apply one SGD step ``W -= learning_rate * dW`` to all four parameters.

    The gradients must be the ones ``ScratchCNN.backward`` returned for the
    current parameter values; calling this before backward completes would
    mix gradients from different functions.
    """
    if learning_rate <= 0:
        raise ValueError(f"learning_rate must be positive, got {learning_rate}")
    model.conv.W -= learning_rate * grads["W1"]
    model.conv.b -= learning_rate * grads["b1"]
    model.dense.W -= learning_rate * grads["W2"]
    model.dense.b -= learning_rate * grads["b2"]


def train_epoch(
    model: ScratchCNN,
    x: np.ndarray,
    y: np.ndarray,
    *,
    batch_size: int,
    learning_rate: float,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Run one SGD epoch: shuffle, forward, loss, backward, update.

    For every mini-batch the order is fixed: ``forward`` (which also caches
    the loss), ``backward`` (the fused ``(P - Y) / B`` logits gradient) and
    only then the parameter update.  The returned loss is the
    sample-weighted mean over all batches.

    Returns:
        ``(mean_training_loss, training_accuracy)`` computed with the
        parameters as they were *before* each batch's update.
    """
    if x.shape[0] == 0:
        raise ValueError("cannot train on an empty dataset")
    total_loss = 0.0
    correct = 0
    for x_batch, y_batch in iterate_minibatches(x, y, batch_size, rng):
        probs, loss = model.forward(x_batch, y_batch)
        grads = model.backward(None, y_batch)
        sgd_update(model, grads, learning_rate)
        total_loss += loss * x_batch.shape[0]
        correct += int(np.sum(probs.argmax(axis=1) == y_batch.argmax(axis=1)))
    return total_loss / x.shape[0], correct / x.shape[0]


# --------------------------------------------------------------------------- #
# Model construction from the experiment configuration
# --------------------------------------------------------------------------- #
def build_model(
    config: Mapping[str, Any] | None = None,
    *,
    seed: int | None = None,
) -> ScratchCNN:
    """Build the frozen ``ScratchCNN`` declared in the experiment configuration.

    The configuration's layer block does not spell out the convolution's
    input-channel count or the dense layer's input width (they follow from
    the layer sequence), so this helper derives them with the validated
    Phase 2 shape arithmetic instead of hard-coding 1 and 1352.
    """
    settings = dict(config) if config is not None else load_experiment_config()
    input_shape, layers = architecture_spec(settings)
    described = describe_architecture(layers, input_shape)

    spec: list[dict[str, Any]] = []
    previous_shape: tuple[int, ...] = input_shape
    for entry, info in zip(layers, described):
        item = dict(entry)
        if item["type"] == "conv2d":
            item["channels"] = int(previous_shape[2])
        elif item["type"] == "dense":
            item["inputs"] = int(np.prod(previous_shape))
        spec.append(item)
        previous_shape = info.output_shape

    resolved_seed = int(settings.get("random_seed", 42) if seed is None else seed)
    return ScratchCNN(spec, seed=resolved_seed)


# --------------------------------------------------------------------------- #
# Checkpoints and history
# --------------------------------------------------------------------------- #
def save_checkpoint(
    path: Path | str,
    model: ScratchCNN,
    *,
    epoch: int,
    val_loss: float,
    val_accuracy: float,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Save all four trainable arrays plus selection metadata to ``.npz``.

    The archive is written with plain arrays and a JSON string, so it loads
    with ``allow_pickle=False``.
    """
    checkpoint_path = Path(path)
    if checkpoint_path.suffix != ".npz":
        checkpoint_path = Path(str(checkpoint_path) + ".npz")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        checkpoint_path,
        conv_W=np.asarray(model.conv.W, dtype=np.float64),
        conv_b=np.asarray(model.conv.b, dtype=np.float64),
        dense_W=np.asarray(model.dense.W, dtype=np.float64),
        dense_b=np.asarray(model.dense.b, dtype=np.float64),
        epoch=np.int64(epoch),
        val_loss=np.float64(val_loss),
        val_accuracy=np.float64(val_accuracy),
        metadata_json=np.array(json.dumps(dict(metadata or {}))),
    )
    return checkpoint_path


def load_checkpoint(path: Path | str, model: ScratchCNN) -> dict[str, Any]:
    """Restore a checkpoint's weights into ``model`` and return its metadata.

    Raises:
        FileNotFoundError: If the checkpoint does not exist.
        ValueError: If an array's shape does not match the model.
    """
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
    with np.load(checkpoint_path, allow_pickle=False) as archive:
        model.conv.W[...] = archive["conv_W"]
        model.conv.b[...] = archive["conv_b"]
        model.dense.W[...] = archive["dense_W"]
        model.dense.b[...] = archive["dense_b"]
        return {
            "epoch": int(archive["epoch"]),
            "val_loss": float(archive["val_loss"]),
            "val_accuracy": float(archive["val_accuracy"]),
            "metadata": json.loads(str(archive["metadata_json"])),
        }


def save_history(path: Path | str, history: Mapping[str, Any]) -> Path:
    """Write the training history as indented JSON (rewritten each epoch)."""
    history_path = Path(path)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("w", encoding="utf-8") as handle:
        json.dump(dict(history), handle, indent=2)
        handle.write("\n")
    return history_path


def load_history(path: Path | str) -> dict[str, Any]:
    """Read a training history JSON file."""
    history_path = Path(path)
    if not history_path.is_file():
        raise FileNotFoundError(f"training history not found: {history_path}")
    with history_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


# --------------------------------------------------------------------------- #
# Training loop
# --------------------------------------------------------------------------- #
def train(
    model: ScratchCNN,
    config: Mapping[str, Any],
    *,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    history_path: Path | str = DEFAULT_HISTORY_PATH,
    checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train the model with mini-batch SGD and record every epoch.

    Each epoch: shuffle the training indices (seeded RNG), iterate the
    mini-batches, ``forward`` -> loss -> ``backward`` -> SGD update, then
    evaluate on the validation split (forward only) and, when the
    validation loss improves, overwrite the best checkpoint.

    The history JSON is rewritten after every epoch, so a crashed run still
    leaves the completed epochs on disk.

    Args:
        model: The model to train (modified in place).
        config: Experiment configuration (batch size, epochs, lr, seed).
        x_train, y_train: Training inputs and integer labels.
        x_val, y_val: Validation inputs and integer labels (never used for
            gradient updates).
        history_path: Destination of the JSON history.
        checkpoint_path: Destination of the best-validation ``.npz``.
        verbose: Print one line per epoch.

    Returns:
        The history dictionary that was written to ``history_path``.
    """
    batch_size = int(config["batch_size"])
    epochs = int(config["initial_epochs"])
    learning_rate = float(config["learning_rate"])
    seed = int(config["random_seed"])
    optimizer = str(config.get("optimizer", "SGD"))

    y_train_hot = one_hot(y_train, num_classes=int(model.dense.W.shape[1]))
    y_val_hot = one_hot(y_val, num_classes=int(model.dense.W.shape[1]))
    shuffle_rng = np.random.default_rng(seed)

    parameter_count = int(sum(parameter.size for parameter in model.parameters()))
    layer_names: list[str] = []
    if isinstance(config.get("architecture"), Mapping):
        input_shape, layer_specs = architecture_spec(dict(config))
        layer_names = [
            info.name for info in describe_architecture(layer_specs, input_shape)
        ]
    history: dict[str, Any] = {
        "metadata": {
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "optimizer": optimizer,
            "loss": str(config.get("loss", "categorical_crossentropy")),
            "loss_reduction": str(config.get("loss_reduction", "mean")),
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "epochs": epochs,
            "random_seed": seed,
            "splits": {
                "train_samples": int(x_train.shape[0]),
                "validation_samples": int(x_val.shape[0]),
                "test_samples": int(config.get("test_samples_total", 0)),
            },
            "model": {
                "total_parameters": parameter_count,
                "layers": layer_names,
            },
        },
        "epochs": [],
        "best": None,
    }

    best_val_loss = float("inf")
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        train_loss, train_acc = train_epoch(
            model, x_train, y_train_hot,
            batch_size=batch_size,
            learning_rate=learning_rate,
            rng=shuffle_rng,
        )
        val_loss, val_acc = evaluate(model, x_val, y_val_hot, batch_size=batch_size)
        duration = time.perf_counter() - started

        record = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "train_accuracy": float(train_acc),
            "val_loss": float(val_loss),
            "val_accuracy": float(val_acc),
            "duration_seconds": float(duration),
            "learning_rate": learning_rate,
        }
        history["epochs"].append(record)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            history["best"] = {
                "epoch": epoch,
                "val_loss": float(val_loss),
                "val_accuracy": float(val_acc),
            }
            save_checkpoint(
                checkpoint_path, model,
                epoch=epoch, val_loss=val_loss, val_accuracy=val_acc,
                metadata={
                    "random_seed": seed,
                    "batch_size": batch_size,
                    "learning_rate": learning_rate,
                    "total_parameters": parameter_count,
                },
            )

        save_history(history_path, history)
        if verbose:
            print(
                f"epoch {epoch}/{epochs}  "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f}  "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}  "
                f"({duration:.1f}s)",
                flush=True,
            )

    return history


# --------------------------------------------------------------------------- #
# Command-line entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    """Prepare splits, train, then evaluate the best checkpoint on the test set."""
    config = load_experiment_config()
    dataset = load_dataset()

    x_all, y_all = dataset["x_train"], dataset["y_train"]
    x_test, y_test = dataset["x_test"], dataset["y_test"]

    validation_per_class = int(config.get("validation_samples_per_class", 100))
    seed = int(config["random_seed"])
    x_train, y_train, x_val, y_val = split_validation(
        x_all, y_all, validation_per_class, seed=seed
    )

    model = build_model(config)
    parameter_count = sum(parameter.size for parameter in model.parameters())

    print("NumPy CNN training (Phase 4)", flush=True)
    print(f"  train      : {x_train.shape[0]} samples", flush=True)
    print(f"  validation : {x_val.shape[0]} samples (from train, {validation_per_class}/class)", flush=True)
    print(f"  test       : {x_test.shape[0]} samples (evaluated once, after selection)", flush=True)
    print(f"  parameters : {parameter_count}", flush=True)

    run_started = time.perf_counter()
    history = train(
        model, config,
        x_train=x_train, y_train=y_train,
        x_val=x_val, y_val=y_val,
    )
    total_duration = time.perf_counter() - run_started

    # Model selection already happened during training: evaluate the saved
    # best-validation checkpoint on the test set exactly once.
    best_info = load_checkpoint(DEFAULT_CHECKPOINT_PATH, model)
    test_loss, test_acc = evaluate(model, x_test, one_hot(y_test), batch_size=256)
    history["test"] = {
        "loss": float(test_loss),
        "accuracy": float(test_acc),
        "checkpoint_epoch": best_info["epoch"],
        "checkpoint_val_loss": best_info["val_loss"],
        "total_training_seconds": float(total_duration),
    }
    save_history(DEFAULT_HISTORY_PATH, history)

    print(
        f"best checkpoint: epoch {best_info['epoch']} "
        f"(val_loss={best_info['val_loss']:.4f})",
        flush=True,
    )
    print(
        f"test loss={test_loss:.4f}  test accuracy={test_acc:.4f}",
        flush=True,
    )
    print(f"total training time: {total_duration:.1f}s", flush=True)
    print(f"history  : {DEFAULT_HISTORY_PATH}", flush=True)
    print(f"checkpoint: {DEFAULT_CHECKPOINT_PATH}", flush=True)


if __name__ == "__main__":
    main()

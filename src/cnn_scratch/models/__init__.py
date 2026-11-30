"""CNN implementations.

Implemented:

* ``architecture.py`` – the frozen architecture from
  ``configs/experiment_config.json``: per-layer output shapes and trainable
  parameter counts, with validation. No layer computation happens here.
* ``layers.py`` (Phase 3) – NumPy convolution, ReLU, max-pooling, flatten,
  dense, stable softmax and categorical cross-entropy layers with manual
  forward and backward passes (pure NumPy, no autograd).
* ``scratch_cnn.py`` (Phase 3) – the scratch model: layer assembly, forward
  propagation and backpropagation returning every gradient.
* ``training.py`` (Phase 4) – mini-batch SGD training: deterministic
  validation split, seeded shuffling, epoch metrics, JSON history, best-loss
  ``.npz`` checkpoint and the ``python -m cnn_scratch.models.training``
  experiment entry point. Parameter updates live here, not in the layers.

Planned:

* ``keras_cnn.py`` – the equivalent Keras/TensorFlow model built from the
  same layer specification for comparison (Phase 5).
"""

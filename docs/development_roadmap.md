# Development Roadmap

Work proceeds in phases. Each phase ends with a working, committed state.
Statuses below reflect what actually exists in the repository, not intentions.

## Phase 1 — Repository foundation, environment, dataset (complete)

- [x] Inspect Python versions and confirm TensorFlow compatibility on Windows
- [x] Isolated `.venv` with pinned dependencies
- [x] Repository structure, `.gitignore`, `.gitattributes`, `LICENSE`
- [x] Balanced Fashion-MNIST subsets (1,000/class train, 200/class test, seed 42)
- [x] Preprocessing: float32, [0, 1], channel axis, integer labels
- [x] Processed `.npz` plus metadata JSON
- [x] Dataset visualisation utilities
- [x] Documentation (README, architecture, dataset, roadmap)
- [x] pytest suite for dataset preparation

**Not in Phase 1:** no layers, no losses, no gradients, no training.

## Phase 2 — Mathematical foundations and architecture design (complete)

- [x] Written derivation of convolution, ReLU, pooling, flatten and dense
      forward passes
- [x] Backpropagation derivations for every layer type
- [x] Cross-entropy, numerically stable softmax and the combined
      softmax-cross-entropy derivative
- [x] Mini-batch gradient averaging and the SGD update rule
- [x] Frozen architecture shared by both implementations, declared in
      `configs/experiment_config.json`:
      `Conv2D(8, 3x3, stride 1, valid) → ReLU → MaxPool2D(2x2, stride 2) →
      Flatten → Dense(10) → Softmax`
- [x] Shape-check table for every layer transition, with and without the batch
      dimension
- [x] Parameter counts derived and validated: 80 (convolution) + 13,530 (dense)
      = 13,610 trainable parameters
- [x] Documentation in `docs/cnn_mathematical_foundations.md` and
      `docs/backpropagation_walkthrough.md`
- [x] Architecture validation module and tests (`models/architecture.py`,
      `tests/test_architecture.py`)

This smaller architecture replaces the earlier outline (two convolutions, `same`
padding, `Dense(64)`): one convolution keeps the parameter count at 13,610 and
makes every derivation and every gradient check small enough to verify by hand.

**Not in Phase 2:** no layer implementation, no forward or backward pass, no
loss function, no optimiser and no training loop. No accuracy or loss figure
exists yet.

## Phase 3 — NumPy layer implementations (complete)

- [x] `Conv2D` forward (im2col or direct) and backward (dW, db, dX)
- [x] `ReLU` forward/backward
- [x] `MaxPool2D` forward/backward with argmax routing
- [x] `Dense` forward/backward
- [x] `Softmax` + categorical cross-entropy, numerically stable
- [x] Gradient checking against finite differences
- [x] Unit tests for each layer (analytic gradient vs. numerical)

Phase 3 also fixes the gradient contract made explicit in the docs: the mean
cross-entropy loss fuses with the softmax into the single logits gradient
`(P - Y) / B`, which `ScratchCNN.backward` hands straight to the dense layer;
`StableSoftmax.backward` remains the general vector-Jacobian product for
arbitrary upstream gradients.  `git diff --check` is clean and the full suite
passes (77 tests).

## Phase 4 — Scratch CNN model and training (complete)

- [x] He/Xavier initialisation with the project seed
- [x] Forward and backward passes over a mini-batch
- [x] SGD update (learning rate 0.01, batch size 32 as a starting point)
- [x] Mini-batch iterator, loss/accuracy history
- [x] Determinism check: identical seeds reproduce identical losses
- [x] Export history to `results/metrics/`

Delivered in `src/cnn_scratch/models/training.py` with tests in
`tests/test_training.py` (14 new tests; full suite 91): stratified validation
split from the training set only, seeded epoch shuffling with the final
incomplete batch preserved, sample-weighted epoch metrics, forward-only
evaluation, best-validation-loss `.npz` checkpoint (`allow_pickle=False`)
and JSON history.  Training is run with
`python -m cnn_scratch.models.training`; see
`docs/numpy_training.md` for the walkthrough and measured results.

**Configuration change (Phase 4):** `initial_epochs` reduced from 5 to 2.
Reason: measured CPU cost of the loop-based convolution (4.3-4.8 s per batch
of 32; 20-23 min per epoch on 9,000 training samples) would have made the
configured 5-epoch run take roughly 1 hour 45 minutes.  Original value 5,
new value 2; batch size 32, learning rate 0.01, seed 42 and the dataset are
unchanged. The validation split fields (`validation_samples_per_class = 100`,
`validation_samples_total = 1000`) were added to the configuration because
Phase 4 needs a validation set for checkpoint selection; it is carved from
the training set only.

## Phase 5 — Keras/TensorFlow reference CNN

- [ ] Equivalent architecture in Keras
- [ ] Same optimiser, loss, batch size and epoch count
- [ ] Training history export to `results/metrics/`
- [ ] Assert both models consume the identical `.npz` arrays

## Phase 6 — Comparison and analysis

- [ ] Accuracy, loss curves, training time per epoch
- [ ] Confusion matrices for both models
- [ ] Error analysis on misclassified samples
- [ ] Discussion of accuracy/speed/complexity trade-offs
- [ ] Fill `report/` with measured results only

## Phase 7 — Finalisation

- [ ] README updated with measured results
- [ ] Reproduction instructions verified from a clean environment
- [ ] Submission package prepared

## Conventions for every phase

1. Commit at each milestone with a descriptive message.
2. Tests before the phase is declared complete.
3. No metric appears in documentation before it has been measured.
4. Configuration changes are recorded in `configs/experiment_config.json` and
   noted here.

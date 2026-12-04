---
title: Metrics
description: The xhaiku metric lifecycle and built-in metric classes.
---

# Metrics

Metrics track quantities during training and validation. They are plain Python
objects with internal state, not JAX PyTrees, so they are updated on the host
after predictions are computed.

## The `Metric` base class

```python
class Metric(ABC):
    def __init__(self, name: str = "metric"): ...
    def update(self, *args, **kwargs) -> None: ...
    def result(self) -> float | jnp.ndarray: ...
    def reset_state(self) -> None: ...
    def __call__(self, *args, **kwargs) -> float | jnp.ndarray: ...
```

`Metric.__call__` resets the metric, calls `update`, and returns `result`. This
is convenient for one-off evaluation:

```python
accuracy = Accuracy()(logits, labels)
```

The trainer uses the longer lifecycle:

1. `reset_state()` before each training epoch.
2. `update(predictions, targets)` after each training batch.
3. `result()` at the end of the training epoch.
4. `reset_state()` before validation.
5. `update(...)` during validation.
6. `result()` at the end of validation.

Metric names are used as keys in the history:

- Training values are stored as `train_<name>`.
- Validation values are stored as `val_<name>`.

## Built-in metrics

| Class | Default name | Update signature | Notes |
| --- | --- | --- | --- |
| `Accuracy` | `accuracy` | `(y_pred, y_true)` | If `y_pred` has more than one dimension, `argmax` is applied. Targets must be class indices. |
| `CategoricalAccuracy` | `categorical_accuracy` | `(y_pred, y_true)` | Thin wrapper around `Accuracy`. |
| `BinaryAccuracy` | `binary_accuracy` | `(y_pred, y_true)` | Flattens inputs and thresholds at `0.5` by default. |
| `TopKAccuracy` | `top_k_accuracy` | `(y_pred, y_true)` | Expects logits or probabilities with shape `(batch, classes)`. Default `k=5`. |
| `Precision` | `precision` | `(y_pred, y_true)` | Binary precision. See the threshold caveat below. |
| `Recall` | `recall` | `(y_pred, y_true)` | Binary recall. See the threshold caveat below. |
| `AUC` | `auc` | `(y_pred, y_true)` | Approximate pairwise ROC AUC. |
| `Mean` | `mean` | `(values)` | Running mean of scalars or arrays. |
| `MeanSquaredError` | `mse` | `(y_pred, y_true)` | Averages over all elements, not over batch items. |
| `MeanAbsoluteError` | `mae` | `(y_pred, y_true)` | Averages over all elements, not over batch items. |

## Accuracy

```python
metric = Accuracy(name="accuracy")
metric.update(logits, targets)
print(metric.result())
```

- If `logits` is `(batch, classes)`, the class index is selected with
  `argmax(axis=-1)`.
- If predictions are already class indices, they are compared directly.
- `targets` are expected to be class indices with shape `(batch,)`, not
  one-hot vectors.

## Binary accuracy

```python
metric = BinaryAccuracy(threshold=0.5, name="binary_accuracy")
metric.update(probabilities, targets)
```

Inputs are flattened. Predictions greater than or equal to `threshold` become
`1.0`; all others become `0.0`.

## Top-k accuracy

```python
metric = TopKAccuracy(k=5, name="top_5_accuracy")
metric.update(logits, targets)
```

The metric sorts predictions along the last axis and checks whether the true
class is among the first `k` indices. Predictions must be two-dimensional.

## Precision and recall

`Precision` and `Recall` are binary metrics with a threshold parameter:

```python
precision = Precision(threshold=0.5, name="precision")
recall = Recall(threshold=0.5, name="recall")
```

Implementation detail: the threshold is applied only when predictions contain
values outside `[0, 1]`. If every prediction is already in `[0, 1]`, the metric
casts the predictions to integers instead of thresholding them. For reliable
results, pass binary labels (`0`/`1`) or values outside `[0, 1]` that need
thresholding.

## AUC

`AUC` collects predictions and targets in Python lists, then computes the
fraction of positive-negative pairs where the positive score is higher. This is
an exact pairwise approximation with `O(n_positive * n_negative)` cost, so it is
not suitable for very large validation sets.

If a batch contains only one class, `AUC.result()` returns `0.0`.

## Mean, MSE, and MAE

```python
mean = Mean(name="loss")
mean.update(loss_value)

mse = MeanSquaredError(name="mse")
mse.update(predictions, targets)

mae = MeanAbsoluteError(name="mae")
mae.update(predictions, targets)
```

- `Mean` accumulates scalars or arrays. For an array, it adds the sum and counts
  every element.
- `MeanSquaredError` and `MeanAbsoluteError` divide the accumulated error by
  `y_pred.size`, not by the batch size. For multi-output models, the result is
  an average over all output elements.

!!! warning "`Mean` cannot be passed to `trainer`"

    The trainer calls `metric.update(predictions, targets)` with two
    arguments. `Mean.update` accepts a single `values` argument, so passing
    `Mean` in `metrics=[...]` raises a `TypeError`. Use `Mean` for one-off
    evaluation (`Mean()(loss_value)`) or wrap it in a two-argument metric.

## Custom metrics

Subclass `Metric` and implement `update`, `result`, and `reset_state`:

```python
import jax.numpy as jnp

from xhaiku.training_tools import Metric


class F1Score(Metric):
    def __init__(self, threshold=0.5, name="f1_score"):
        super().__init__(name)
        self.threshold = threshold
        self.tp = 0
        self.fp = 0
        self.fn = 0

    def update(self, predictions, targets):
        predictions = jnp.asarray(predictions).flatten()
        targets = jnp.asarray(targets).flatten()
        predicted = jnp.where(predictions >= self.threshold, 1, 0)
        self.tp += int(jnp.sum((predicted == 1) & (targets == 1)))
        self.fp += int(jnp.sum((predicted == 1) & (targets == 0)))
        self.fn += int(jnp.sum((predicted == 0) & (targets == 1)))

    def result(self):
        if self.tp + self.fp + self.fn == 0:
            return 0.0
        precision = self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0
        recall = self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    def reset_state(self):
        self.tp = 0
        self.fp = 0
        self.fn = 0
```

Pass it to the trainer like any built-in metric:

```python
metrics=[F1Score(name="f1"), Accuracy(name="accuracy")]
```

## Where metric history lives

The trainer appends one dictionary per epoch to
`checkpoint.extras["metrics_history"]`. Each entry includes:

- `epoch`
- `train_loss`
- `val_loss` (or `None`)
- `epoch_time`
- `global_step`
- `timestamp`
- `train_<metric name>` for every metric
- `val_<metric name>` when a validation loader is present

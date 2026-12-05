---
title: Custom metrics
description: Implement and use a custom xhaiku metric.
---

# Custom metrics

Every metric subclasses `xhaiku.training_tools.Metric` and implements three
methods:

```python
from xhaiku.training_tools import Metric


class MyMetric(Metric):
    def update(self, *args, **kwargs):
        ...

    def result(self):
        ...

    def reset_state(self):
        ...
```

The trainer resets metrics before each epoch, calls `update` after each batch,
and reads `result` at the end of the epoch.

## Example: F1 score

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

## Use the metric

```python
from xhaiku.training_tools import Accuracy, trainer

result = trainer(
    train_fn,
    optimizer,
    [train_loader, val_loader],
    checkpoint=initial_checkpoint,
    config=config,
    metrics=[
        F1Score(name="f1"),
        Accuracy(name="accuracy"),
    ],
)
```

The history will contain `train_f1`, `val_f1`, `train_accuracy`, and
`val_accuracy`.

## One-off evaluation

`Metric.__call__` resets the metric, updates it, and returns the result:

```python
f1 = F1Score()(predictions, targets)
```

## Design guidelines

- Keep metric state on the host in plain Python or NumPy values. The trainer
  calls metrics outside JAX transformations.
- Convert JAX arrays with `jnp.asarray` or `.tolist()` before accumulating into
  Python scalars.
- Return a plain `float` when possible.
- Implement `reset_state` so the trainer can reuse the same object across
  epochs.
- Choose a unique `name`; it becomes the history key suffix.

## Caveats

Metrics are updated with auxiliary predictions returned by `train_fn` or
`val_fn`, not with probabilities or labels unless your function returns them.
For example, `Accuracy` applies `argmax` to logits automatically, while a custom
metric may need to do so explicitly. Return predictions from the same forward
pass:

```python
def train_fn(params, batch, *, is_training=True):
    x, y = batch
    logits = model.forward(x, params=params)
    loss = compute_loss(logits, y)
    return loss, {"predictions": logits}
```

The trainer also accepts `(loss, predictions)`. A scalar-only loss works when
no metrics are requested; requesting metrics without auxiliary predictions
raises a `ValueError` explaining the required output.

---
title: Custom metric
description: Add an F1 score to a binary classifier.
---

# Custom metric

This example trains a binary classifier and tracks both binary accuracy and a
custom F1 score. The model returns probabilities, so the metric threshold of
`0.5` is meaningful.

```python title="custom_metric.py"
import jax
import jax.numpy as jnp
import haiku as hk
import numpy as np
import optax

from xhaiku import transform
from xhaiku.data import NumpyDataLoader
from xhaiku.training_tools import (
    BinaryAccuracy,
    Checkpoint,
    Metric,
    TrainConfig,
    trainer,
)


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


class BinaryMLP(hk.Module):
    def __call__(self, x):
        x = hk.Linear(64)(x)
        x = jax.nn.relu(x)
        return jax.nn.sigmoid(hk.Linear(1)(x))


def make_arrays(num_samples, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(num_samples, 32)).astype(np.float32)
    y = rng.integers(0, 2, size=(num_samples, 1), dtype=np.int32)
    return x, y


def make_train_fn(model):
    def train_fn(params, batch, *, is_training=True):
        x, y = batch
        probabilities = model.forward(x, params=params)
        y = y.reshape(-1, 1)
        loss = -jnp.mean(
            y * jnp.log(probabilities + 1e-7)
            + (1.0 - y) * jnp.log(1.0 - probabilities + 1e-7)
        )
        return loss, {"predictions": probabilities}

    return train_fn


def main():
    rng = jax.random.PRNGKey(0)
    model = transform(rng, input_shape=(1, 32))(BinaryMLP)
    train_fn = make_train_fn(model)

    optimizer = optax.adam(1e-3)
    initial_checkpoint = Checkpoint(
        params=model.params,
        optimizer_state=optimizer.init(model.params),
    )

    config = TrainConfig(
        num_epochs=5,
        log_interval=10,
        checkpoint_dir="./checkpoints",
    )

    train_loader = NumpyDataLoader(
        make_arrays(1280, seed=1),
        batch_size=64,
        shuffle=True,
        seed=42,
    ).to_jax()
    val_loader = NumpyDataLoader(
        make_arrays(320, seed=2),
        batch_size=64,
    ).to_jax()

    result = trainer(
        train_fn,
        optimizer,
        [train_loader, val_loader],
        checkpoint=initial_checkpoint,
        config=config,
        metrics=[
            BinaryAccuracy(name="binary_accuracy"),
            F1Score(name="f1"),
        ],
    )

    for row in result.extras["metrics_history"]:
        print(
            f"epoch={row['epoch']} "
            f"val_f1={row['val_f1']:.4f} "
            f"val_binary_accuracy={row['val_binary_accuracy']:.4f}"
        )


if __name__ == "__main__":
    main()
```

## Notes

- The metric name becomes the history key suffix: `train_f1` and `val_f1`.
- `BinaryAccuracy` thresholds probabilities at `0.5`.
- The custom F1 metric receives the same raw predictions as the built-in
  metric.
- The trainer resets both metrics at the start of each epoch and before
  validation.
- The loaders use Grain for re-iterable epochs and transfer output batches to
  JAX arrays with `.to_jax()`.

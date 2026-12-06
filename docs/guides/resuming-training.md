---
title: Resuming training
description: Load a checkpoint and continue a training run.
---

# Resuming training

Checkpoints contain the model parameters, optimizer state, current step, and
current epoch. Loading one restores the training state.

## 1. Load the checkpoint

```python
from pathlib import Path

from xhaiku.training_tools import Checkpoint, TrainConfig, trainer

checkpoint_path = Path("./checkpoints/step_00000003.zip")
restored = Checkpoint.load(checkpoint_path)

print(restored.epoch)  # 3
print(restored.step)   # global step at the end of epoch 3
```

## 2. Set the total epoch target

`TrainConfig.num_epochs` is the total number of epochs you want the run to
reach, not the number of additional epochs.

```python
config = TrainConfig(
    num_epochs=10,          # run through epoch 10
    log_interval=10,
    save_strategy={"epoch": 1},
    checkpoint_dir="./checkpoints",
)
```

With `restored.epoch == 3`, the trainer runs epochs 4 through 10.

## 3. Continue training

```python
result = trainer(
    train_fn,
    optimizer,
    [train_loader, val_loader],
    checkpoint=restored,
    config=config,
    metrics=metrics,
)
```

The trainer reuses `restored.optimizer_state` when it is present. If it is
`None`, the trainer initializes a fresh optimizer state from the optimizer and
the restored parameters.

## Complete example

This example matches the [Basic MLP example](../examples/basic-mlp.md). Run
that example first to create `./checkpoints/step_00000003.zip`, then run this
script from the same directory. The model architecture must match the saved
parameters.

```python
import jax
import jax.numpy as jnp
import haiku as hk
import numpy as np
import optax

from xhaiku import transform
from xhaiku.data import NumpyDataLoader
from xhaiku.training_tools import Accuracy, Checkpoint, TrainConfig, trainer


class MLP(hk.Module):
    def __call__(self, x):
        x = hk.Linear(256)(x)
        x = jax.nn.relu(x)
        x = hk.Linear(128)(x)
        x = jax.nn.relu(x)
        return hk.Linear(10)(x)


def make_arrays(num_samples, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(num_samples, 784)).astype(np.float32)
    y = rng.integers(0, 10, size=num_samples, dtype=np.int32)
    return x, y


def make_train_fn(model):
    def train_fn(params, batch, *, is_training=True):
        x, y = batch
        logits = model.forward(x, params=params)
        loss = jnp.mean(
            optax.softmax_cross_entropy_with_integer_labels(logits, y)
        )
        return loss, {"predictions": logits}

    return train_fn


rng = jax.random.PRNGKey(42)
model = transform(rng, input_shape=(1, 784))(MLP)
train_fn = make_train_fn(model)
optimizer = optax.adam(1e-3)

restored = Checkpoint.load("./checkpoints/step_00000003.zip")

config = TrainConfig(
    num_epochs=10,
    log_interval=10,
    save_strategy={"epoch": 1},
    checkpoint_dir="./checkpoints",
)

train_loader = NumpyDataLoader(
    make_arrays(1600, seed=1),
    batch_size=32,
    shuffle=True,
    seed=42,
    drop_remainder=True,
).to_jax()
val_loader = NumpyDataLoader(
    make_arrays(320, seed=2),
    batch_size=32,
).to_jax()

result = trainer(
    train_fn,
    optimizer,
    [train_loader, val_loader],
    checkpoint=restored,
    config=config,
    metrics=[Accuracy(name="accuracy")],
)

print(f"Finished at epoch {result.epoch}, step {result.step}")
```

## Important details

- Scheduled checkpoint filenames use the global step: `step_00000003.zip`
  corresponds to `step == 3`. The epoch-boundary save in the Basic MLP example
  also has `epoch == 3`.
- Saving another checkpoint with the same global step overwrites the file.
- The final checkpoint uses `epoch=config.num_epochs`.
- If `config.num_epochs` is less than or equal to `restored.epoch`, the loop
  performs no training and returns a final checkpoint with the configured epoch.
- Only `extras["metrics_history"]` is read from the restored checkpoint.
  Arbitrary extras and metadata are not preserved.
- The resumed run uses re-iterable Grain-backed dataloaders. Each new trainer
  epoch gets a fresh iterator; the current trainer does not restore a
  mid-epoch dataloader position.

## Starting from a checkpoint but a new optimizer

If you intentionally want a fresh optimizer state, clear it before training:

```python
restored.optimizer_state = None
```

The trainer will call `optimizer.init(restored.params)`.

## Security

`Checkpoint.load` uses `pickle`. Only load checkpoints you created or otherwise
trust.

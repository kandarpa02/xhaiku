---
title: Resuming training
description: Continue training from a saved xhaiku checkpoint.
---

# Resuming training

This example assumes `./checkpoints/epoch_0003.zip` already exists. It loads
the checkpoint and continues through epoch 10. Use the same architecture and
parameter structure as the saved checkpoint; the example matches the
[Basic MLP](basic-mlp.md) model.

```python title="resume_training.py"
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


def main():
    rng = jax.random.PRNGKey(42)
    model = transform(rng, input_shape=(1, 784))(MLP)
    train_fn = make_train_fn(model)
    optimizer = optax.adam(1e-3)

    restored = Checkpoint.load("./checkpoints/epoch_0003.zip")
    print(f"Resuming at epoch {restored.epoch}, step {restored.step}")

    config = TrainConfig(
        num_epochs=10,
        log_interval=10,
        checkpoint_interval=1,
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
        train_static_argnames=("is_training",),
    )

    print(f"Finished at epoch {result.epoch}, step {result.step}")


if __name__ == "__main__":
    main()
```

## Key points

- `num_epochs=10` means “train until epoch 10,” not “train 10 more epochs.”
- The restored optimizer state is reused when present.
- The restored metrics history is extended with the new epochs.
- The final checkpoint uses `epoch=10`.
- Dataloaders are re-iterable Grain pipelines, not functions. The training
  loader reshuffles deterministically on each new epoch.
- Recreate the exact model architecture and optimizer configuration used for
  the checkpoint before loading its parameters and optimizer state.

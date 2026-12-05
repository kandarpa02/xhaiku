---
title: Basic MLP
description: Train a small classifier with xhaiku.
---

# Basic MLP

This program trains a two-hidden-layer MLP on synthetic 784-dimensional
classification data.

```python title="basic_mlp.py"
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


def loss_fn(params, batch, apply_fn):
    x, y = batch
    logits = apply_fn(x, params=params)
    return jnp.mean(
        optax.softmax_cross_entropy_with_integer_labels(logits, y)
    )


def main():
    rng = jax.random.PRNGKey(42)
    model = transform(rng, input_shape=(1, 784))(MLP)

    optimizer = optax.adam(learning_rate=1e-3)
    initial_checkpoint = Checkpoint(
        params=model.params,
        optimizer_state=optimizer.init(model.params),
    )

    config = TrainConfig(
        num_epochs=5,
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
        model.forward,
        loss_fn,
        optimizer,
        [train_loader, val_loader],
        checkpoint=initial_checkpoint,
        config=config,
        metrics=[Accuracy(name="accuracy")],
    )

    for row in result.extras["metrics_history"]:
        print(
            f"epoch={row['epoch']} "
            f"train_loss={row['train_loss']:.4f} "
            f"val_loss={row['val_loss']:.4f} "
            f"train_accuracy={row['train_accuracy']:.4f} "
            f"val_accuracy={row['val_accuracy']:.4f}"
        )


if __name__ == "__main__":
    main()
```

## What to look for

- `transform` returns a setup function; calling it with `MLP` returns a
  `Bucket`.
- `model.forward` is passed directly to the trainer. The trainer JIT-compiles
  it.
- The first loader has 50 batches per epoch; the second has 10. Both are
  re-iterable Grain-backed loaders. The training loader reshuffles each epoch.
- `Accuracy` receives logits and integer labels and applies `argmax`
  internally.
- `checkpoint_dir` enables one checkpoint per epoch.

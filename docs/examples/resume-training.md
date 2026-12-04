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
import optax

from xhaiku import transform
from xhaiku.training_tools import Accuracy, Checkpoint, TrainConfig, trainer


class MLP(hk.Module):
    def __call__(self, x):
        x = hk.Linear(256)(x)
        x = jax.nn.relu(x)
        x = hk.Linear(128)(x)
        x = jax.nn.relu(x)
        return hk.Linear(10)(x)


def make_batches(steps, seed):
    for step in range(steps):
        key = jax.random.fold_in(jax.random.PRNGKey(seed), step)
        x = jax.random.normal(key, (32, 784))
        y = jax.random.randint(
            jax.random.fold_in(key, 1), (32,), 0, 10
        )
        yield x, y


def loss_fn(params, batch, apply_fn):
    x, y = batch
    logits = apply_fn(x, params=params)
    return jnp.mean(
        optax.softmax_cross_entropy_with_integer_labels(logits, y)
    )


def main():
    rng = jax.random.PRNGKey(42)
    model = transform(rng, input_shape=(1, 784))(MLP)
    optimizer = optax.adam(1e-3)

    restored = Checkpoint.load("./checkpoints/epoch_0003.zip")
    print(f"Resuming at epoch {restored.epoch}, step {restored.step}")

    config = TrainConfig(
        num_epochs=10,
        log_interval=10,
        checkpoint_interval=1,
        checkpoint_dir="./checkpoints",
    )

    result = trainer(
        model.forward,
        loss_fn,
        optimizer,
        [list(make_batches(50, seed=1)), list(make_batches(10, seed=2))],
        checkpoint=restored,
        config=config,
        metrics=[Accuracy(name="accuracy")],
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
- Dataloaders are lists, not functions, because the trainer iterates them
  directly and re-iterates them each epoch.
- Recreate the exact model architecture and optimizer configuration used for
  the checkpoint before loading its parameters and optimizer state.

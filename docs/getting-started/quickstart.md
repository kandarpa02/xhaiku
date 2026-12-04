---
title: Quick start
description: Train a Haiku model with xhaiku in a few steps.
---

# Quick start

This example defines a small Haiku MLP, initializes it with `transform`, and
trains it for three epochs with the built-in `trainer`. It uses synthetic data
so the program is self-contained.

!!! note "Install Optax"

    The example uses Optax as the optimizer. Optax is not a declared xhaiku
    dependency, so install it first:

    ```bash
    python -m pip install optax
    ```

!!! warning "Dataloaders are iterables, not loader functions"

    `trainer` iterates each item in `dataloaders` directly. Pass a list or
    another re-iterable object of batches. A generator object is exhausted
    after one epoch, and a loader function raises
    `TypeError: 'function' object is not iterable`. The example calls the
    generator function and wraps the result in `list(...)`.

## Complete example

```python title="quickstart.py"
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


def make_loader(steps, seed):
    """Yield (x, y) batches."""
    for step in range(steps):
        key = jax.random.fold_in(jax.random.PRNGKey(seed), step)
        x = jax.random.normal(key, (32, 784))
        y = jax.random.randint(
            jax.random.fold_in(key, 1),
            (32,),
            minval=0,
            maxval=10,
        )
        yield x, y


def loss_fn(params, batch, apply_fn):
    x, y = batch
    logits = apply_fn(x, params=params)
    return jnp.mean(
        optax.softmax_cross_entropy_with_integer_labels(logits, y)
    )


# 1. Initialize the model. input_shape is the shape of the dummy input.
rng = jax.random.PRNGKey(42)
model = transform(rng, input_shape=(1, 784))(MLP)

# 2. Create an optimizer and the initial training state.
optimizer = optax.adam(learning_rate=1e-3)
initial_checkpoint = Checkpoint(
    params=model.params,
    optimizer_state=optimizer.init(model.params),
)

# 3. Configure the training loop.
config = TrainConfig(
    num_epochs=3,
    log_interval=5,
    checkpoint_interval=1,
    checkpoint_dir="./checkpoints",
)

# 4. Materialize the batches as lists. The trainer iterates the loaders
#    directly, so each loader must be re-iterable across epochs.
train_loader = list(make_loader(20, seed=1))
val_loader = list(make_loader(5, seed=2))

result = trainer(
    model.forward,
    loss_fn,
    optimizer,
    [train_loader, val_loader],
    checkpoint=initial_checkpoint,
    config=config,
    metrics=[Accuracy(name="accuracy")],
)

# 5. Inspect the history stored in the returned checkpoint.
for row in result.extras["metrics_history"]:
    print(
        f"epoch={row['epoch']} "
        f"train_loss={row['train_loss']:.4f} "
        f"val_loss={row['val_loss']:.4f} "
        f"val_accuracy={row['val_accuracy']:.4f}"
    )
```

## What happens

1. `transform(rng, input_shape=(1, 784))` returns a setup function.
2. Calling that setup function with `MLP` creates a `Bucket` containing
   initialized `params` and a `forward` function.
3. `Checkpoint` holds the parameters and the optimizer state.
4. `trainer` iterates the training loader, computes gradients with
   `jax.value_and_grad`, applies the optimizer updates, and iterates the
   validation loader after each epoch.
5. Because `checkpoint_dir` is set, a checkpoint is written after each epoch.
6. The returned checkpoint contains the final parameters, optimizer state, and
   a `metrics_history` list under `extras`.

## Expected console output

The trainer prints a banner, per-step logs, an epoch summary, and checkpoint
paths. The exact loss values depend on the random data and device.

```text
================================================================================
Training Started: ...
Total Epochs: 3
Resuming from Epoch: 0, Step: 0
Tracking Metrics: accuracy
================================================================================
[Epoch 1/3] Step 5 | Train Loss: ... | accuracy: ...
...
✓ Checkpoint saved: checkpoints/epoch_0001.zip
--------------------------------------------------------------------------------
```

## Next steps

- Learn the contracts behind `transform` in
  [Model transformation](../concepts/model-transformation.md).
- Understand the loop in [Training loop](../concepts/training-loop.md).
- Add validation and resume from disk in
  [Training a model](../guides/training.md).

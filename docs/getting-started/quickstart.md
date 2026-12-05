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

!!! tip "Grain-backed dataloaders"

    `NumpyDataLoader` accepts NumPy array pairs, `.npy` path pairs, `.npz`
    archives, or `(x, y)` samples. It is re-iterable across epochs, supports
    deterministic shuffling, batching, and prefetching, and can convert output
    batches to JAX arrays. See [Data loading](../guides/data-loading.md).

## Complete example

```python title="quickstart.py"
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
    """Create an aligned pair of synthetic NumPy arrays."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(num_samples, 784)).astype(np.float32)
    y = rng.integers(0, 10, size=num_samples, dtype=np.int32)
    return x, y


def train_fn(params, batch, *, is_training=True):
    x, y = batch
    # Static training mode is specialized by the compiled train/eval steps.
    logits = model.forward(x, params=params)
    loss = jnp.mean(
        optax.softmax_cross_entropy_with_integer_labels(logits, y)
    )
    return loss, {"predictions": logits}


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

# 4. Build re-iterable Grain-backed loaders. Each epoch reshuffles the
#    training samples deterministically from the base seed.
train_loader = NumpyDataLoader(
    make_arrays(640, seed=1),
    batch_size=32,
    shuffle=True,
    seed=42,
    drop_remainder=True,
).to_jax()
val_loader = NumpyDataLoader(
    make_arrays(160, seed=2),
    batch_size=32,
).to_jax()

result = trainer(
    train_fn,
    optimizer,
    [train_loader, val_loader],
    checkpoint=initial_checkpoint,
    config=config,
    metrics=[Accuracy(name="accuracy")],
    train_static_argnames=("is_training",),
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
4. `trainer` runs `train_fn` in one compiled step that computes gradients and
   applies optimizer updates. Validation reuses `train_fn` by default with
   static `is_training=False`; pass `val_fn` when validation needs different
   behavior or static options.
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

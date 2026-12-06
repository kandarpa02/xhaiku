---
title: Training a model
description: Build a train and validation loop with xhaiku.
---

# Training a model

This guide builds a complete training run with separate training and validation
loaders, accuracy tracking, and per-epoch checkpoints.

## 1. Define the model

```python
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
```

## 2. Initialize the model

```python
rng = jax.random.PRNGKey(42)
model = transform(rng, input_shape=(1, 784))(MLP)
```

`input_shape` is the exact shape of the dummy input used for initialization.
The leading `1` is a batch dimension.

## 3. Write the loss function

```python
def train_fn(params, batch, *, is_training=True):
    x, y = batch
    logits = model.forward(x, params=params)
    loss = jnp.mean(
        optax.softmax_cross_entropy_with_integer_labels(logits, y)
    )
    return loss, {"predictions": logits}
```

The loss function owns the model invocation. When using a `main()` function,
create it with a factory such as `make_train_fn(model)` so the model is captured
correctly. The trainer supplies `is_training=True` for its compiled training
step and `False` for its compiled evaluation step. Returning auxiliary
predictions lets metrics reuse the same forward pass.

## 4. Create dataloaders

`NumpyDataLoader` provides a Grain-backed pipeline that is directly compatible
with `trainer`. It accepts arrays, `.npy` path pairs, `.npz` archives, or `(x,
y)` samples. Use `drop_remainder=True` to keep training batch shapes static.

```python
import numpy as np

from xhaiku.data import NumpyDataLoader


def make_arrays(num_samples, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(num_samples, 784)).astype(np.float32)
    y = rng.integers(0, 10, size=num_samples, dtype=np.int32)
    return x, y


train_loader = NumpyDataLoader(
    make_arrays(1600, seed=1),
    batch_size=32,
    shuffle=True,
    seed=42,
    drop_remainder=True,
    prefetch_buffer_size=2,
).to_jax()

val_loader = NumpyDataLoader(
    make_arrays(320, seed=2),
    batch_size=32,
).to_jax()
```

Every trainer epoch calls `iter(train_loader)` and receives a fresh Grain
iterator. See [Data loading](data-loading.md) for file sources, transforms,
prefetching, and JIT-compiled batch operations.

Use the tuple form `(x, y)` or a dictionary with `"x"` and `"y"` keys so the
trainer can update metrics.

## 5. Create the optimizer and initial checkpoint

```python
optimizer = optax.adam(learning_rate=1e-3)

initial_checkpoint = Checkpoint(
    params=model.params,
    optimizer_state=optimizer.init(model.params),
)
```

If `optimizer_state` is omitted, the trainer initializes it with
`optimizer.init(params)`.

## 6. Configure the loop

```python
config = TrainConfig(
    num_epochs=5,
    log_interval=10,
    save_strategy={"epoch": 1},
    checkpoint_dir="./checkpoints",
)
```

| Field | Meaning |
| --- | --- |
| `num_epochs` | Total target epoch count. |
| `log_interval` | Print a step log every N training batches when positive. `None` disables step logs. |
| `save_strategy` | Save every N epochs and/or N global steps. Default: `{"epoch": 1}`. |
| `checkpoint_dir` | Directory for `step_XXXXXXXX.zip` checkpoint files. |
| `show_progress` | Display a tqdm progress bar per epoch. |

## 7. Train

```python
result = trainer(
    train_fn,
    optimizer,
    [train_loader, val_loader],
    checkpoint=initial_checkpoint,
    config=config,
    metrics=[Accuracy(name="accuracy")],
)
```

The trainer compiles one training step containing the model call, loss,
gradients, and optimizer/parameter updates. Validation uses a separate compiled
step and runs after every training epoch.

### Use a separate validation function when needed

If the training function has a training-only default, provide `val_fn` instead
of relying on the same function for validation:

```python
def val_fn(params, batch):
    x, y = batch
    logits = model.forward(x, params=params, is_training=False)
    loss = jnp.mean(
        optax.softmax_cross_entropy_with_integer_labels(logits, y)
    )
    return loss, {"predictions": logits}


result = trainer(
    train_fn,
    optimizer,
    [train_loader, val_loader],
    checkpoint=initial_checkpoint,
    config=config,
    metrics=[Accuracy(name="accuracy")],
    val_fn=val_fn,
    train_static_kwargs=None,
    val_static_kwargs=None,
)
```

When `val_fn` is omitted, `train_fn` and its static configuration are reused
for validation. Attach static names with `{train_fn: [...]}` and
`{val_fn: [...]}`; a separate plain `val_fn` has no static arguments by
default. Additional values use `train_static_kwargs` and `val_static_kwargs`.

To print step logs, set a positive `log_interval`. The default is
`log_interval=None`, which prints only epoch summaries. Set `show_progress=False`
to disable the per-epoch tqdm bar in scripts or CI.

## 8. Inspect the history

```python
for row in result.extras["metrics_history"]:
    print(
        f"epoch={row['epoch']} "
        f"train_loss={row['train_loss']:.4f} "
        f"val_loss={row['val_loss']:.4f} "
        f"train_accuracy={row['train_accuracy']:.4f} "
        f"val_accuracy={row['val_accuracy']:.4f}"
    )
```

The returned checkpoint also contains the final `params`, `optimizer_state`,
`step`, and `epoch`.

## Training without validation

Pass a single loader:

```python
result = trainer(
    train_fn,
    optimizer,
    [train_loader],
    checkpoint=initial_checkpoint,
    config=config,
    metrics=[Accuracy(name="accuracy")],
)
```

In this case `val_loss` is `None` and no `val_*` metric keys are added to the
history.

## Training without checkpoints

Leave `checkpoint_dir` as `None`:

```python
config = TrainConfig(num_epochs=5)
```

The trainer still returns the final checkpoint in memory, but writes nothing to
disk.

## Notes on data pipelines

`NumpyDataLoader` is the recommended pipeline for NumPy, `.npy`, and `.npz`
data. The trainer accepts any other re-iterable loader as long as it:

1. Is an iterable of batches, not a function.
2. Can be iterated once per epoch, so avoid a one-shot generator.
3. Produces tuple/list batches of at least two items or dicts with `"x"` and
   `"y"` keys if you want metrics to update.
4. Contains at least one batch per epoch.

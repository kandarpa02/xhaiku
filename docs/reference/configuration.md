---
title: Configuration
description: Trainer configuration and runtime contracts.
---

# Configuration

xhaiku has no configuration file and no environment variables. All
configuration is passed as Python objects to `transform`, `Checkpoint`, and
`trainer`.

## `TrainConfig`

```python
from xhaiku.training_tools import TrainConfig

config = TrainConfig(
    num_epochs=10,
    log_interval=10,
    save_strategy={"epoch": 1},
    checkpoint_dir="./checkpoints",
)
```

| Field | Default | Behavior |
| --- | --- | --- |
| `num_epochs` | `10` | The loop runs from `checkpoint.epoch` to `num_epochs - 1`. This is a total target, not an increment. |
| `log_interval` | `None` | Print a step log every N batches when set to a positive integer. `None` disables step logs. |
| `save_strategy` | `{"epoch": 1}` | Independent epoch and/or global-step save intervals. `{}` disables scheduled saves. |
| `checkpoint_dir` | `None` | Directory passed to `Checkpoint.save`. `None` disables disk writes. |
| `show_progress` | `True` | Display a tqdm progress bar per training epoch. Set `False` to disable rendering. |

## Save strategy

`save_strategy` accepts independent `"epoch"` and `"step"` schedules:

```python
# Every epoch (default)
save_strategy={"epoch": 1}

# Every 1000 global training steps
save_strategy={"step": 1000}

# Both schedules; a coincident trigger produces one final archive
save_strategy={"step": 1000, "epoch": 1}

# Disable scheduled saves
save_strategy={}
```

Values must be positive integers. Unknown keys and invalid values raise
`ValueError`. Step triggers use the global `checkpoint.step`, including when
resuming. Epoch saves occur after validation. Step saves occur immediately
after the corresponding training batch and do not include the current epoch's
validation result. Scheduled filenames are `step_XXXXXXXX.zip`, avoiding
collisions between multiple saves in one epoch.

See [Checkpoint management](../guides/checkpoints.md) for resume semantics and
filenames.

## Model configuration

The model is configured by the Haiku module itself and by the arguments to
`transform`:

```python
model = transform(
    rng=jax.random.PRNGKey(0),
    input_shape=(1, 784),
    dtype=jnp.float32,
)(MyModule)
```

- `rng` must be a `jax.Array`.
- `input_shape` is the exact dummy input shape.
- `dtype=None` uses the JAX default dtype.

## Dataloader contract

```python
from xhaiku.data import NumpyDataLoader

train_loader = NumpyDataLoader(
    "train.npz",
    batch_size=32,
    shuffle=True,
    seed=42,
    drop_remainder=True,
).to_jax()
```

- Each loader must be an iterable of batches, not a function.
- The trainer iterates it directly once per epoch.
- `NumpyDataLoader` supplies re-iterable, Grain-backed batches for NumPy,
  `.npy`, and `.npz` sources.
- A loader function raises `TypeError: 'function' object is not iterable`.
- A generator object works for one epoch and is then exhausted. Use
  `NumpyDataLoader` or another re-iterable object for multiple epochs.
- The first loader is training data; the second is validation data.
- Only the first two loaders are used.
- Each loader should contain at least one batch per epoch.

See [Data loading](../guides/data-loading.md) for the complete configuration.

## Batch contract

Metrics are updated only for these batch shapes:

```python
# Tuple or list with at least two items
(x, y)

# Dictionary with x and y keys
{"x": x, "y": y}
```

The loss function receives the batch unchanged. It is responsible for
interpreting the contents.

## Loss contract

```python
def train_fn(params, batch, *, is_training=True):
    x, y = batch
    logits = model.forward(x, params=params)
    loss = compute_loss(logits, y)
    return loss, {"predictions": logits}
```

The training and optional validation functions own their model invocations.
The trainer JIT-compiles one training step including loss, gradients, and
optimizer/parameter updates, plus a separate evaluation step.

Static names are attached to each function using `{function: static_names}`. A
plain callable has no static arguments. When `is_training` is configured, it is
`True` for training and `False` for validation. Additional values use
`train_static_kwargs` and `val_static_kwargs`.

`val_fn=None` reuses `train_fn` and its static configuration. A separate plain
`val_fn` has no static arguments by default, so training-only settings do not
leak into evaluation. Use `{val_fn: [...]}` to configure validation explicitly.

A scalar loss is sufficient when no metrics are requested. For metrics, return
`(loss, predictions)` or `(loss, {"predictions": predictions})` to reuse the
same forward pass.

Use separate functions when training and validation have different model
behavior or static options. This prevents a training-only default such as
`is_training=True` from leaking into evaluation.

## Optimizer contract

The optimizer must provide:

```python
opt_state = optimizer.init(params)
updates, opt_state = optimizer.update(grads, opt_state, params)
```

The trainer applies updates as `params + updates` with
`jax.tree_util.tree_map`. Optax optimizers follow this convention.

## Metric contract

A metric must provide:

```python
metric.reset_state()
metric.update(predictions, targets)
value = metric.result()
metric.name
```

The trainer stores values as `train_<name>` and `val_<name>` in the metrics
history.

## Checkpoint configuration

A checkpoint can be created with any of these fields:

```python
Checkpoint(
    params=params,
    optimizer_state=opt_state,
    step=0,
    epoch=0,
    extras={},
    metadata={},
)
```

The trainer reads `params`, `optimizer_state`, `epoch`, `step`, and
`extras["metrics_history"]`. It does not preserve other extras or metadata.
Optax's `optimizer_state` includes any learning-rate schedule counter, so
schedule progress is restored automatically.

## Device selection

xhaiku does not configure devices. JAX selects available devices according to
the installed JAX build and environment. Check with:

```python
import jax
print(jax.devices())
```

## Version

The package version is defined in two places and both currently report
`0.1.0`:

- `pyproject.toml`: `[project].version`
- `xhaiku/__init__.py`: `__version__`

## No hidden state

The trainer does not use global state, singletons, or implicit configuration
files. Two calls with the same arguments and the same initial checkpoint start
from the same state, subject to JAX's own random-number behavior.

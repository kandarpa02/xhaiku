---
title: Troubleshooting
description: Common xhaiku errors and how to fix them.
---

# Troubleshooting

## `ValueError: 'rng' has to be jax.Array`

`transform` checks the random key type:

```python
if not isinstance(rng, jax.Array):
    raise ValueError(...)
```

Use a JAX key:

```python
rng = jax.random.PRNGKey(42)
# or
rng = jax.random.key(42)
```

Do not pass a Python integer or a NumPy random generator.

## Shape mismatch during initialization

`input_shape` is used verbatim for the dummy input. It is not automatically
given a batch dimension.

- For batch-dependent layers such as batch normalization, include the batch
  axis: `input_shape=(1, 784)`.
- For simple `hk.Linear` stacks, `(784,)` can also work, but `(1, 784)` is the
  safer default.
- Check that the model's first layer expects the feature dimension you provide.

## `UnicodeEncodeError` when a checkpoint is saved

The trainer prints a `✓` character after saving a checkpoint. On a Windows
console using an ASCII or legacy encoding, that character can cause
`UnicodeEncodeError` even though the checkpoint file has been written. Run
Python in UTF-8 mode or use a UTF-8 terminal:

=== "PowerShell"

    ```powershell
    $env:PYTHONUTF8 = "1"
    python train.py
    ```

=== "macOS / Linux"

    ```bash
    export PYTHONUTF8=1
    python train.py
    ```

## Checkpoint loading fails

Verify:

1. The path points to an existing `epoch_XXXX.zip` file.
2. The archive contains `checkpoint.bin`.
3. The file was created by `Checkpoint.save`.
4. The checkpoint was produced with a compatible Python and package
   environment. Pickle is not a stable cross-version interchange format.

Example:

```python
from pathlib import Path
from xhaiku.training_tools import Checkpoint

path = Path("./checkpoints/step_00000003.zip")
print(path.exists())
restored = Checkpoint.load(path)
```

## Metrics do not appear in the console output

Check:

- You passed `metrics=[...]` to `trainer`.
- The list is not empty.
- Each metric has a `name`.
- Your batches are tuples/lists of at least two items or dicts with `"x"` and
  `"y"` keys.
- Your loader contains at least one batch.
- Your loss returns auxiliary predictions: `return loss, {"predictions": logits}`.
  Scalar-only losses cannot supply metrics.

When `log_interval=None` (the default), per-step logs are disabled. Set a
positive integer to enable them. Epoch summaries always print metric values.

## Validation metrics are `None` or missing

Provide a second loader:

```python
trainer(
    train_fn,
    optimizer,
    dataloaders=[train_loader, val_loader],
    checkpoint=initial_checkpoint,
)
```

The trainer treats the first loader as training and the second as validation.
Only two loaders are used; additional entries are ignored.

## Validation uses training-only behavior

By default, `val_fn=None` reuses `train_fn` for validation. If your training
function has a training-only default such as `is_training=True`, provide a
separate validation function:

```python
def val_fn(params, batch):
    x, y = batch
    logits = model.forward(x, params=params, is_training=False)
    loss = compute_loss(logits, y)
    return loss, {"predictions": logits}


result = trainer(
    train_fn,
    optimizer,
    [train_loader, val_loader],
    checkpoint=initial_checkpoint,
    val_fn=val_fn,
    train_static_kwargs=None,
    val_static_kwargs=None,
)
```

For static JIT options, attach names directly to each function with
`{train_fn: [...]}` and `{val_fn: [...]}`. A separate plain `val_fn` has no
static arguments by default, so training-only options are not inherited.
Additional values use `train_static_kwargs` and `val_static_kwargs`.

## `TypeError: 'function' object is not iterable`

The trainer iterates each dataloader directly; it does not call it. Pass a
`NumpyDataLoader` or another re-iterable batch source:

```python
from xhaiku.data import NumpyDataLoader

# Correct: a Grain-backed iterable of batches.
train_loader = NumpyDataLoader(
    (x_arr, y_arr),
    batch_size=32,
    shuffle=True,
    seed=42,
)
```

A generator object also iterates, but it is exhausted after one epoch. Avoid
passing a generator object directly to `trainer`.

## NPZ loading reports missing keys

The default member names are `x` and `y`. Configure names that match your
archive:

```python
loader = NumpyDataLoader.from_npz(
    "train.npz",
    keys=("images", "labels"),
    batch_size=32,
)
```

The error lists the available keys. NPZ arrays must have matching first
dimensions, and `mmap=True` is available only for `.npy` files.

## JIT compilation fails inside a dataloader transform

Only pure numerical functions passed to `.jax_map()` are compiled. Do not call
`np.load`, use NumPy operations on traced JAX arrays, advance iterators, or
return data-dependent shapes from a JIT-compiled transform. Use `.map()` for
host-side NumPy preprocessing, and `.jax_map()` for pure `jax.numpy` batch
operations. Use `jit=False` while debugging.

## Grain worker processes fail on Windows

`NumpyDataLoader` rejects `num_workers > 0` on Windows because Grain's
multiprocess shared-memory transport is unreliable there. Use host-side thread
prefetching instead:

```python
loader = NumpyDataLoader(
    ("train_x.npy", "train_y.npy"),
    batch_size=128,
    mmap=True,
    num_threads=4,
    prefetch_buffer_size=8,
)
```

## Validation loader runs out of batches after the first epoch

This usually means a generator object was passed instead of a re-iterable
loader. The first epoch consumes it, so later epochs see no batches. Use
`NumpyDataLoader` or another re-iterable container.

## `ValueError` for logging configuration

`log_interval` must be `None` or a positive integer. `save_strategy` accepts
positive epoch and/or global-step intervals. Use `log_interval=None` to disable
per-step logs while retaining epoch summaries.

## `distributed_trainer` raises `NotImplementedError`

`distributed_trainer` is a placeholder. It is exported for API completeness but
has no implementation. Use `trainer` for single-process training.

## `TracerBoolConversionError` with `is_training`

A Python branch on a JAX-traced boolean fails. Configure the flag through the
function mapping and accept it as a keyword argument in your training function:

```python
def train_fn(params, batch, *, is_training=True):
    if is_training:
        return training_loss(params, batch)
    return evaluation_loss(params, batch)


trainer(
    {train_fn: "is_training"},
    optimizer,
    [train_loader, val_loader],
    checkpoint=initial_checkpoint,
)
```

The trainer supplies `True` for its compiled training step and `False` for its
compiled evaluation step when `is_training` is configured through the mapping.
Additional static values are provided through `train_static_kwargs`.

## Metrics require auxiliary predictions

When `metrics` is nonempty, the loss must return predictions alongside the
loss:

```python
return loss, {"predictions": logits}
# or
return loss, logits
```

This avoids a second forward pass. A scalar loss is valid only when metrics are
not requested.

## Dropout or other stochastic layers fail

`Bucket.forward` defaults `rng_key` to `None`, which works for deterministic
modules but not for modules that require randomness. Your loss function owns
the model invocation, so supply and manage keys there:

```python
def train_fn(params, batch, *, is_training=True):
    x, y = batch
    key = jax.random.fold_in(jax.random.PRNGKey(0), x.shape[0])
    logits = model.forward(x, params=params, rng_key=key)
    return compute_loss(logits, y)
```

For real stochastic training, manage and update the key between steps.

## `pip install xhaiku` fails

xhaiku is not currently published on PyPI. Install from source:

```bash
git clone https://github.com/kandarpa02/xhaiku.git
cd xhaiku
python -m pip install -e .
```

## Optax is missing

Optax is used in the examples but is not a declared xhaiku dependency:

```bash
python -m pip install optax
```

The trainer itself only requires an object with `.init()` and `.update()`.

## Training does not use a GPU or TPU

JAX controls device placement. Check what JAX sees:

```python
import jax
print(jax.devices())
```

If only CPU devices are listed, install the JAX build appropriate for your
accelerator. See the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html).

## Memory usage is high

- Reduce the batch size in your loader.
- Reduce the number of batches per epoch.
- Save checkpoints less often by increasing the `save_strategy` interval.
- Avoid retaining large Python lists of device arrays.
- Use a smaller model or gradient accumulation in a custom training loop.

## Loss is `nan` or `inf`

xhaiku does not add gradient clipping or loss scaling. Check:

- The learning rate.
- The loss function's numerical stability.
- Input normalization.
- Whether the optimizer includes clipping or other safeguards.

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

path = Path("./checkpoints/epoch_0003.zip")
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

If `log_interval` is larger than the number of training batches, per-step logs
will not appear, but the epoch summary still prints metric values.

## Validation metrics are `None` or missing

Provide a second loader:

```python
trainer(
    model.forward,
    loss_fn,
    optimizer,
    dataloaders=[train_loader, val_loader],
    checkpoint=initial_checkpoint,
)
```

The trainer treats the first loader as training and the second as validation.
Only two loaders are used; additional entries are ignored.

## `TypeError: 'function' object is not iterable`

The trainer iterates each dataloader directly; it does not call it. Pass an
iterable of batches:

```python
# Wrong: this is a function.
train_loader = make_loader(50, seed=1)

# Correct: a re-iterable list of batches.
train_loader = list(make_loader(50, seed=1))
```

A generator object also iterates, but it is exhausted after one epoch. Wrap it
in `list(...)` if training runs for more than one epoch.

## Validation loader runs out of batches after the first epoch

This usually means a generator object was passed instead of a re-iterable
container. The first epoch consumes it, so later epochs see no batches.
Materialize it with `list(...)` or return a fresh iterable from your data
pipeline.

## `ZeroDivisionError` or a modulo error

`log_interval` and `checkpoint_interval` must be positive integers. A value of
`0` causes a modulo-by-zero error in the loop.

## `distributed_trainer` raises `NotImplementedError`

`distributed_trainer` is a placeholder. It is exported for API completeness but
has no implementation. Use `trainer` for single-process training.

## Dropout or other stochastic layers fail

The trainer calls:

```python
apply_fn_jitted(x, params=params)
```

It does not supply an RNG key. `Bucket.forward` defaults `rng_key` to `None`,
which works for deterministic modules but not for modules that require
randomness.

Wrap the forward function so it supplies a key:

```python
def forward_with_rng(x, params):
    return model.forward(x, params=params, rng_key=jax.random.PRNGKey(0))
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
- Save checkpoints less often by increasing `checkpoint_interval`.
- Avoid retaining large Python lists of device arrays.
- Use a smaller model or gradient accumulation in a custom training loop.

## Loss is `nan` or `inf`

xhaiku does not add gradient clipping or loss scaling. Check:

- The learning rate.
- The loss function's numerical stability.
- Input normalization.
- Whether the optimizer includes clipping or other safeguards.

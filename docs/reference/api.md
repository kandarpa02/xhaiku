---
title: API reference
description: Public xhaiku functions, classes, and methods.
---

# API reference

## Package exports

```python
from xhaiku import Bucket, Checkpoint, transform
```

| Name | Kind | Defined in |
| --- | --- | --- |
| `transform` | function | `xhaiku/base.py` |
| `Bucket` | dataclass | `xhaiku/base.py` |
| `Checkpoint` | dataclass | `xhaiku/training_tools/checkpoint.py` |
| `__version__` | string | `xhaiku/__init__.py` |
| `__author__` | string | `xhaiku/__init__.py` |

`__version__` is `"0.1.0"` and `__author__` is `"Kandarpa Sarkar"`.

## `transform`

```python
transform(
    rng: rngtype,
    input_shape: Sequence[int],
    dtype: d_type = None,
) -> Callable[[haiku_model], Bucket]
```

Creates a setup function that initializes a Haiku module.

| Parameter | Type | Description |
| --- | --- | --- |
| `rng` | `jax.Array` | JAX random key used for parameter initialization. |
| `input_shape` | `Sequence[int]` | Exact shape of the dummy input passed to the module. |
| `dtype` | `jnp.dtype or None` | Optional dtype for the dummy input. `None` uses the JAX default. |

**Returns:** A callable `setup(module)` that returns a `Bucket`.

**Raises:** `ValueError` if `rng` is not a `jax.Array`.

```python
import jax
from xhaiku import transform

setup = transform(jax.random.PRNGKey(0), input_shape=(1, 784))
model = setup(MyModule)
```

The module class is constructed with no arguments. Parameters are initialized
from `rng` and `jnp.zeros(input_shape, dtype=dtype)`.

## `Bucket`

```python
@dataclass
class Bucket:
    params: PyTree
    forward: Callable
```

| Attribute | Type | Description |
| --- | --- | --- |
| `params` | `PyTree` | Initialized model parameters. |
| `forward` | `Callable` | Applies the transformed module. |

`forward` has the effective signature:

```python
forward(x, params, rng_key=None)
```

Call it with keyword parameters:

```python
output = model.forward(x, params=model.params)
```

The `rng_key` is passed through to `hk.transform(...).apply`. Use `None` for
deterministic modules and provide a key for modules that use randomness.

## `trainer`

```python
trainer(
    train_fn: Callable | dict[Callable, str | Iterable[str]],
    optimizer,
    dataloaders: List[Iterable],
    checkpoint: Checkpoint,
    config: Optional[TrainConfig] = None,
    metrics: Optional[List[Metric]] = None,
    val_fn: Optional[Callable | dict[Callable, str | Iterable[str]]] = None,
    train_static_kwargs=None,
    val_static_kwargs=None,
) -> Checkpoint
```

High-level training loop.

| Parameter | Contract |
| --- | --- |
| `train_fn` | Callable `(params, batch)` or `{callable: static_names}`. Plain callables have no static arguments. |
| `val_fn` | Optional validation callable or mapping. A separate function has no static arguments by default; omission reuses `train_fn` and its configuration. |
| `train_static_kwargs` | Additional static training argument values. |
| `val_static_kwargs` | Additional static validation argument values. |
| `optimizer` | Object with `.init(params)` and `.update(grads, opt_state, params)`. |
| `dataloaders` | `[train_loader, val_loader]`. First is required; second is optional. Each is an iterable of batches that the trainer iterates once per epoch. |
| `checkpoint` | Initial `Checkpoint`; must not be `None`. |
| `config` | `TrainConfig`; defaults to `TrainConfig()`. |
| `metrics` | Optional list of `Metric` objects; defaults to `[]`. |

**Returns:** A final `Checkpoint` with parameters, optimizer state, step, epoch,
configuration, metrics history, and completion metadata.

**Raises:**

- `ValueError` if `dataloaders` is empty.
- `ValueError` if `checkpoint` is `None`.
- `ValueError` if `log_interval` is not `None` or a positive integer.
- `ValueError` if `save_strategy` contains unknown keys or non-positive values.

The trainer compiles one training step containing the forward pass, backward
pass, optimizer update, and parameter update. Evaluation uses a separate JIT
compiled step. When `{train_fn: "is_training"}` is used, the trainer supplies
`True` for training and `False` for evaluation. Plain callables have no static
arguments. A separate plain `val_fn` also has no static arguments by default.

For metrics, return `(loss, {"predictions": predictions})` or
`(loss, predictions)` from the loss. Auxiliary predictions reuse the forward
pass used for the loss; no separate `model_apply` function is needed.

The trainer does not shuffle or batch data, apply a scheduler, or perform early
stopping.

!!! warning "Pass iterables, not loader functions"

    The trainer iterates each dataloader directly. A function raises
    `TypeError: 'function' object is not iterable`, and a generator object is
    exhausted after one epoch. Use a list or another re-iterable object.

## `NumpyDataLoader`

```python
from xhaiku.data import NumpyDataLoader

NumpyDataLoader(
    source,
    *,
    batch_size=32,
    shuffle=False,
    seed=None,
    drop_remainder=False,
    keys=("x", "y"),
    mmap=False,
    dtype=None,
    map_fn=None,
    num_threads=0,
    prefetch_buffer_size=2,
    num_workers=0,
    per_worker_buffer_size=1,
)
```

Grain-backed, re-iterable loader yielding `(x, y)` batches. Each iteration is
one epoch. Every epoch gets a fresh Grain iterator and, with shuffling enabled,
a deterministic epoch-specific order.

| Parameter | Description |
| --- | --- |
| `source` | `(x, y)` NumPy arrays, `(x_path, y_path)` `.npy` paths, one `.npz` path, or an iterable of `(x, y)` samples. |
| `batch_size` | Positive number of samples per batch. |
| `shuffle` | Enable deterministic shuffling. Requires `seed`. |
| `seed` | Base integer seed from `0` through `2**32 - 1`. |
| `drop_remainder` | Drop incomplete final batches to keep shapes static. |
| `keys` | NPZ member names for inputs and targets. Default: `("x", "y")`. |
| `mmap` | Read `.npy` inputs with `mmap_mode="r"`. Not available for `.npz`. |
| `dtype` | Input dtype or `(x_dtype, y_dtype)` pair. `None` leaves dtypes unchanged. |
| `map_fn` | Optional host-side sample transform applied before batching. |
| `num_threads` | Grain reader threads. Default: `0`. |
| `prefetch_buffer_size` | Host-side prefetch buffer. Default: `2`; `0` disables it. |
| `num_workers` | Grain worker processes on supported non-Windows platforms. |
| `per_worker_buffer_size` | Buffered elements per worker process. |

### Constructors

```python
NumpyDataLoader.from_arrays(x, y, **options)
NumpyDataLoader.from_npy(x_path, y_path, **options)
NumpyDataLoader.from_npz(path, keys=("x", "y"), **options)
```

### Methods

```python
len(loader)                         # batches per epoch
iter(loader)                        # fresh one-epoch iterator
loader.epochs(num_epochs)           # re-iterable multi-epoch sequence
loader.map(transform)               # host-side per-sample transform
loader.jax_map(transform, key=None, jit=True)  # per-batch JAX transform
loader.to_jax(device=None)           # convert output leaves to JAX arrays
```

`.map()` and `.jax_map()` return new loaders. With `key`, a JAX transform is
called as `transform(batch, derived_key)`. Only pure JAX batch functions are
JIT-compiled; file reading, Python iteration, shuffling, and prefetching remain
host-side. See [Data loading](../guides/data-loading.md).

## `TrainConfig`

```python
@dataclass
class TrainConfig:
    num_epochs: int = 10
    log_interval: Optional[int] = None
    checkpoint_dir: Optional[str] = None
    show_progress: bool = True
    save_strategy: dict[str, int] | None = None
```

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `num_epochs` | `int` | `10` | Total target epoch count. |
| `log_interval` | `int or None` | `None` | Print a step log every N batches when set to a positive integer. `None` disables step logs. |
| `save_strategy` | `dict[str, int] or None` | `{"epoch": 1}` | Save every N epochs and/or N global steps. `{}` disables scheduled saves. |
| `show_progress` | `bool` | `True` | Display a tqdm progress bar per training epoch. |
| `checkpoint_dir` | `str or None` | `None` | Directory for checkpoint archives. `None` disables saving. |

## `Checkpoint`

```python
@dataclass
class Checkpoint:
    params: PyTree
    optimizer_state: PyTree | None = None
    step: int = 0
    epoch: int = 0
    extras: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
```

| Attribute | Type | Default | Description |
| --- | --- | --- | --- |
| `params` | `PyTree` | required | Model parameters. |
| `optimizer_state` | `PyTree or None` | `None` | Optimizer state, including any learning-rate schedule counter. |
| `step` | `int` | `0` | Global training step. |
| `epoch` | `int` | `0` | Current epoch. |
| `extras` | `dict` | `{}` | Application-specific data, including metrics history. |
| `metadata` | `dict` | `{}` | Descriptive metadata. |

### `Checkpoint.update`

```python
update(
    *,
    params=None,
    optimizer_state=None,
    step=None,
    epoch=None,
    extras=None,
) -> None
```

Updates the supplied fields in place. `metadata` is not accepted.

### `Checkpoint.to_dict`

```python
to_dict() -> dict
```

Returns a shallow dictionary of the checkpoint fields. Pytrees such as the
optimizer state are preserved as-is.

### `Checkpoint.save`

```python
save(directory, *, prefix="epoch") -> pathlib.Path
```

Creates `directory` if needed, writes `epoch_XXXX.zip` by default, and returns
the path. `prefix="step"` writes `step_XXXXXXXX.zip` using the checkpoint's
global step. The archive contains one `checkpoint.bin` entry with a pickled
dictionary.

### `Checkpoint.load`

```python
@classmethod
load(path) -> Checkpoint
```

Reads an `epoch_XXXX.zip` archive and returns a `Checkpoint`. Uses
`pickle.loads`; only load trusted files. Unknown legacy entries such as
`scheduler_state` are ignored.

## Metrics

All metrics subclass `Metric`:

```python
class Metric(ABC):
    def __init__(self, name: str = "metric"): ...
    def update(self, *args, **kwargs) -> None: ...
    def result(self) -> float | jnp.ndarray: ...
    def reset_state(self) -> None: ...
    def __call__(self, *args, **kwargs) -> float | jnp.ndarray: ...
```

`Metric.__call__` resets, updates, and returns the result.

### Classification metrics

| Class | Constructor | `update` arguments |
| --- | --- | --- |
| `Accuracy` | `Accuracy(name="accuracy")` | `y_pred, y_true` |
| `CategoricalAccuracy` | `CategoricalAccuracy(name="categorical_accuracy")` | `y_pred, y_true` |
| `BinaryAccuracy` | `BinaryAccuracy(threshold=0.5, name="binary_accuracy")` | `y_pred, y_true` |
| `TopKAccuracy` | `TopKAccuracy(k=5, name="top_k_accuracy")` | `y_pred, y_true` |
| `Precision` | `Precision(threshold=0.5, name="precision")` | `y_pred, y_true` |
| `Recall` | `Recall(threshold=0.5, name="recall")` | `y_pred, y_true` |
| `AUC` | `AUC(name="auc")` | `y_pred, y_true` |

`Accuracy` accepts logits with shape `(batch, classes)` or class indices.
Targets are class indices. `TopKAccuracy` requires two-dimensional predictions.
`Precision` and `Recall` threshold only when predictions fall outside `[0, 1]`.

### Regression metrics

| Class | Constructor | `update` arguments |
| --- | --- | --- |
| `Mean` | `Mean(name="mean")` | `values` |
| `MeanSquaredError` | `MeanSquaredError(name="mse")` | `y_pred, y_true` |
| `MeanAbsoluteError` | `MeanAbsoluteError(name="mae")` | `y_pred, y_true` |

`MeanSquaredError` and `MeanAbsoluteError` average over all prediction
elements, not over batch items.

!!! warning "`Mean` is not a trainer metric"

    `trainer` calls `metric.update(predictions, targets)`. `Mean.update` takes a
    single `values` argument, so `Mean` works for one-off evaluation but raises
    `TypeError` if passed in `metrics=[...]`.

## `distributed_trainer`

```python
distributed_trainer(
    train_fn,
    optimizer,
    dataloaders,
    checkpoint,
    config=None,
    strategy="data_parallel",
) -> Checkpoint
```

Exported but not implemented. Calling it raises `NotImplementedError`.

## Type aliases

```python
from xhaiku.typing import PyTree, Transformed, d_type, haiku_model, rngtype
```

| Alias | Definition |
| --- | --- |
| `Transformed` | `Union[Callable, dict[jax.Array]]` |
| `haiku_model` | `Type[hk.Module]` |
| `rngtype` | `jax.Array` |
| `d_type` | `jnp.dtype or None` |
| `PyTree` | Recursive union of `jax.Array`, `dict[str, PyTree]`, `list[PyTree]`, and `tuple[PyTree, ...]` |

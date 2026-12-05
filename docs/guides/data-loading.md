---
title: Data loading
description: Load NumPy, NPY, and NPZ data with Grain and JAX transforms.
---

# Data loading

`xhaiku.data.NumpyDataLoader` is a re-iterable, Grain-backed pipeline for
NumPy data. It reads samples, validates them, optionally shuffles them, and
yields `(x, y)` batches directly compatible with `trainer`.

[Grain](https://github.com/google/grain) provides the lazy dataset graph,
deterministic epoch shuffling, batching, and host-side prefetching. JAX handles
optional numerical batch transforms and device transfer.

## Supported sources

### NumPy arrays

Pass an aligned `(x, y)` pair. The first dimension indexes samples.

```python
import numpy as np

from xhaiku.data import NumpyDataLoader

x = np.random.default_rng(0).normal(size=(1000, 784)).astype(np.float32)
y = np.random.default_rng(1).integers(0, 10, size=1000, dtype=np.int32)

train_loader = NumpyDataLoader(
    (x, y),
    batch_size=32,
    shuffle=True,
    seed=42,
    drop_remainder=True,
).to_jax()
```

The explicit constructor is equivalent:

```python
train_loader = NumpyDataLoader.from_arrays(
    x, y, batch_size=32, shuffle=True, seed=42
)
```

### NPY files

Pass two `.npy` paths, one for inputs and one for targets:

```python
train_loader = NumpyDataLoader.from_npy(
    "train_x.npy",
    "train_y.npy",
    batch_size=128,
    shuffle=True,
    seed=42,
    mmap=True,
).to_jax()
```

`mmap=True` uses NumPy's read-only `mmap_mode="r"` for both arrays. Samples are
read by index rather than copied into a second in-memory dataset. Both files
must contain arrays with the same first dimension.

The source-pair form is equivalent:

```python
train_loader = NumpyDataLoader(
    ("train_x.npy", "train_y.npy"), batch_size=128, mmap=True
)
```

### NPZ archives

Pass one `.npz` path. The default member names are `x` and `y`:

```python
train_loader = NumpyDataLoader.from_npz(
    "train.npz",
    batch_size=128,
    shuffle=True,
    seed=42,
).to_jax()
```

For different member names:

```python
train_loader = NumpyDataLoader.from_npz(
    "train.npz",
    keys=("images", "labels"),
    batch_size=128,
)
```

NPZ archives cannot be memory-mapped with `mmap=True`; their arrays are loaded
when the loader is created. NumPy loading uses `allow_pickle=False`.

### Lists, tuples, and sample iterables

You can also provide a sequence or iterable of `(x, y)` samples:

```python
samples = [
    (np.array([0.0, 1.0], dtype=np.float32), 0),
    (np.array([1.0, 0.0], dtype=np.float32), 1),
]

loader = NumpyDataLoader(samples, batch_size=2)
```

One-shot sample generators are materialized once when the loader is created.
The resulting loader itself is re-iterable.

## Use with the trainer

The loader is an iterable, not a loader function. The existing trainer contract
is unchanged:

```python
result = trainer(
    model.forward,
    loss_fn,
    optimizer,
    [train_loader, val_loader],
    checkpoint=initial_checkpoint,
    config=config,
    metrics=[Accuracy()],
)
```

Each `iter(loader)` returns an independent one-epoch iterator. When shuffling is
enabled, the trainer gets a different deterministic order on each epoch. The
same base seed reproduces the same sequence of epochs in another run.

For manual multi-epoch iteration, use `epochs(n)`:

```python
for batch in train_loader.epochs(5):
    x, y = batch
```

`epochs(n)` returns a re-iterable sequence and yields `n * len(loader)` batches.
It uses Grain's epoch-aware shuffle. Plain `for batch in train_loader` always
means **one epoch** and always starts from epoch zero.

## Batching and dtypes

```python
loader = NumpyDataLoader(
    (x, y),
    batch_size=128,
    drop_remainder=True,
    dtype=(np.float32, np.int32),
).to_jax()
```

| Option | Behavior |
| --- | --- |
| `batch_size` | Number of samples per batch. Default: `32`. |
| `drop_remainder` | Drop an incomplete final batch. Useful for fixed JIT input shapes. Default: `False`. |
| `dtype` | One dtype for inputs, or an `(x_dtype, y_dtype)` pair. `None` leaves either array unchanged. |
| `len(loader)` | Number of batches in one epoch. |

The loader validates that inputs and targets have a leading sample dimension,
the dataset is nonempty, and their first dimensions match. Samples within a
batch must have compatible shapes so Grain can stack them.

!!! tip "Use static shapes for training"

    A partial final batch has a different leading dimension and can trigger a
    new JIT compilation. `drop_remainder=True` avoids that when every sample
    has the same shape. The default keeps all samples.

## Host-side sample transforms

`.map()` transforms each **sample before batching** using NumPy or other Python
code. It returns a new loader and leaves the original unchanged.

```python
def normalize(sample):
    x, y = sample
    return x.astype(np.float32) / 255.0, y


train_loader = (
    NumpyDataLoader("train.npz", batch_size=128, shuffle=True, seed=42)
    .map(normalize)
    .to_jax()
)
```

You can also supply `map_fn=normalize` to the constructor. These functions run
on the host, not inside `jax.jit`.

## JIT-compiled JAX batch transforms

`.jax_map()` transforms a complete batch and compiles the function with
`jax.jit` by default:

```python
def normalize_batch(batch):
    x, y = batch
    x = x.astype(jnp.float32)
    return (x - x.mean()) / (x.std() + 1e-6), y


train_loader = train_loader.jax_map(normalize_batch)
```

For stochastic augmentation, provide a JAX key and accept a second argument:

```python
import jax
import jax.numpy as jnp


def add_noise(batch, key):
    x, y = batch
    noise = 0.01 * jax.random.normal(key, x.shape)
    return x + noise, y


train_loader = train_loader.jax_map(
    add_noise,
    key=jax.random.PRNGKey(42),
)
```

The loader folds the base key with the epoch and batch index. Repeated runs are
reproducible, while different batches and epochs receive different noise.
Transforms run in the order they are added.

Set `jit=False` to debug a JAX transform without compilation.

!!! warning "What JIT can and cannot compile"

    Only pure numerical functions passed to `.jax_map()` are JIT-compiled. The
    dataloader as a whole cannot be compiled: reading `.npy`/`.npz` files,
    advancing a Python iterator, and managing a prefetch queue are host-side
    operations. Keep file I/O and Python state outside the JAX function.

    A JIT-compatible batch function returns arrays with statically known shapes
    and dtypes and does not read files, call `next()`, or use NumPy operations
    on traced JAX values.

`.to_jax()` converts every output leaf with `jnp.asarray` and transfers it to
the default JAX device. Choose a specific device when needed:

```python
loader = loader.to_jax(device=jax.devices()[0])
```

Without `.to_jax()`, Grain batches are NumPy arrays; JAX transforms return JAX
arrays if `.jax_map()` is used.

## Host-side prefetching

Thread prefetching can overlap host preparation with training:

```python
loader = NumpyDataLoader(
    ("train_x.npy", "train_y.npy"),
    batch_size=128,
    mmap=True,
    num_threads=4,
    prefetch_buffer_size=8,
)
```

The buffer size counts prefetched batches. In-memory arrays default to
`num_threads=0` and `prefetch_buffer_size=2`. Tune these based on data size,
storage latency, preprocessing cost, and available memory. Worker threads and
buffers retain additional host memory.

## Multiprocess prefetching

On supported non-Windows platforms, Grain worker processes can parallelize
CPU-heavy preprocessing:

```python
loader = NumpyDataLoader(
    "train.npz",
    batch_size=128,
    num_workers=4,
    prefetch_buffer_size=0,
    per_worker_buffer_size=2,
)
```

Set `prefetch_buffer_size=0` when enabling workers; thread prefetching and
multiprocess prefetching are separate modes. On Windows, worker processes are
rejected with `NotImplementedError` because Grain's shared-memory transport is
unreliable there. Use `num_threads` instead.

On platforms that spawn processes, run training under a main guard:

```python
if __name__ == "__main__":
    main()
```

Sources and host transforms must be picklable for worker processes. Prefer
module-level functions over local lambdas in this mode.

## Validation and limitations

- Array pairs and NPZ members must have matching first dimensions.
- `.npy` paths must point to existing files with the `.npy` suffix; `.npz`
  sources must use the `.npz` suffix.
- NPZ members default to `x` and `y`; configure `keys` otherwise.
- `shuffle=True` requires an explicit integer `seed` for reproducibility.
- Samples in a batch must have compatible shapes.
- Pickled/object arrays are disabled through `allow_pickle=False`.
- `.jax_map()` is for pure numerical batch functions, not file I/O or iterators.
- `to_jax()` does not itself prefetch device buffers or implement distributed
  sharding.
- The current trainer does not checkpoint a mid-epoch dataloader position.
  Resuming a checkpoint starts the next trainer epoch with a fresh iterator.

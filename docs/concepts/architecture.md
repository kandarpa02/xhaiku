---
title: Architecture
description: How the xhaiku modules fit together.
---

# Architecture

xhaiku has four cooperating layers: model transformation, training tools, data
loading, and the type system. The library is small enough that the entire
public surface can be read in one sitting.

## Data flow

```text
Haiku module class
        │
        ▼
transform(rng, input_shape, dtype)
        │  returns a setup function
        ▼
setup(ModuleClass)
        │  creates a dummy input, calls hk.transform(...).init(...)
        ▼
Bucket(params, forward)
        │
        ├── forward(x, params=params, rng_key=None)
        │
        ▼
trainer(model.forward, loss_fn, optimizer, dataloaders, checkpoint, config, metrics)
        │
        ├── training batches  ──► gradients ──► optimizer update
        ├── validation batches
        ├── metric updates
        └── checkpoint writes
        ▼
Checkpoint(params, optimizer_state, step, epoch, extras, metadata)
```

## Layer 1: model transformation

`xhaiku/base.py` contains two public objects:

- `Bucket` — a dataclass with `params` and `forward`.
- `transform` — a wrapper around `hk.transform` that builds a dummy input,
  initializes parameters, and returns a setup function.

`transform` validates that the random key is a `jax.Array`, then captures the
key, shape, and dtype in a closure. The returned setup function accepts a
Haiku module class, constructs it, transforms it, and initializes it.

## Layer 2: training tools

`xhaiku/training_tools/` contains:

| Module | Contents |
| --- | --- |
| `trainer.py` | `TrainConfig`, `trainer`, `distributed_trainer` |
| `checkpoint.py` | `Checkpoint` |
| `metrics.py` | `Metric` and the built-in metric classes |

`xhaiku/data/` contains `NumpyDataLoader`, a Grain-backed pipeline for NumPy
arrays, `.npy` path pairs, and `.npz` archives. It supports re-iterable epochs,
host-side transforms and prefetching, and optional JIT-compiled JAX batch
transforms. See [Data loading](../guides/data-loading.md).

The trainer owns the loop, but it deliberately does not own data loading,
shuffling, batching, scheduling, or model architecture. Those remain the
caller's responsibility.

## Layer 3: data loading

`xhaiku/data/` provides a Grain-backed `NumpyDataLoader` for NumPy, NPY, and NPZ
sources. File I/O, shuffling, batching, and host prefetching stay outside JAX.
Pure numerical batch transforms can be JIT-compiled separately.

## Layer 4: type system

`xhaiku/typing.py` defines aliases used throughout the package:

| Alias | Meaning |
| --- | --- |
| `Transformed` | A callable or a dictionary of JAX arrays. |
| `haiku_model` | `Type[hk.Module]`, a Haiku module class. |
| `rngtype` | `jax.Array`, a JAX random key. |
| `d_type` | `jnp.dtype` or `None`. |
| `PyTree` | A recursive union of arrays, dictionaries, lists, and tuples. |

## Design principles

- **Functional state.** Parameters and optimizer state are explicit values;
  the trainer does not hide them in a global object.
- **Small public surface.** The top-level package exports only `transform`,
  `Bucket`, and `Checkpoint`. Everything else is available from
  `xhaiku.training_tools`.
- **Small public surface.** The top-level package exports only `transform`,
  `Bucket`, and `Checkpoint`. Everything else is available from
  `xhaiku.training_tools` and `xhaiku.data`.
- **Re-iterable dataloaders.** `xhaiku.data.NumpyDataLoader` uses Grain for
  lazy NumPy, `.npy`, and `.npz` loading, deterministic shuffling, batching,
  and host-side prefetching. JAX transformations apply to individual batches.
- **JAX-native.** The trainer uses `jax.jit` for the model apply function and
  `jax.value_and_grad` for gradients.
- **JAX-native.** The trainer uses `jax.jit` for the model apply function and
  `jax.value_and_grad` for gradients.

## What is not implemented

`distributed_trainer` is exported, but it currently raises
`NotImplementedError`. There is no built-in distributed, pipeline, or mixed
precision strategy. Use `trainer` for single-process training.

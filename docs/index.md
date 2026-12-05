---
title: Home
description: Hassle-free machine learning with Haiku and JAX.
---

# xhaiku

<div class="hero" markdown>

**Hassle-free machine learning with Haiku and JAX.**

xhaiku is a small, high-level library built on top of
[DeepMind's Haiku](https://github.com/deepmind/dm-haiku). It initializes Haiku
modules from a random key and an input shape, gives you a ready-to-call forward
function, and provides a training loop with metrics, validation, and
checkpointing.

<div class="hero-actions" markdown>
[Get started](getting-started/index.md){ .md-button .md-button--primary }
[API reference](reference/api.md){ .md-button }
</div>

</div>

## Quick links

<div class="grid cards" markdown>

-   **[Installation](getting-started/installation.md)**

    ---

    Install xhaiku from source, verify the environment, and install Optax for
    the training examples.

-   **[Quick start](getting-started/quickstart.md)**

    ---

    Define a Haiku module, initialize it, and train it with the built-in
    trainer.

-   **[Architecture](concepts/architecture.md)**

    ---

    See how the model transformation, training loop, metrics, and checkpoints
    fit together.

-   **[Data loading](guides/data-loading.md)**

    ---

    Load NumPy, NPY, and NPZ data with Grain, prefetching, and JIT-compiled
    JAX batch transforms.

-   **[API reference](reference/api.md)**

    ---

    Look up the public functions, dataclasses, metrics, and type aliases.

</div>

## What xhaiku provides

| Capability | Entry point |
| --- | --- |
| Initialize a Haiku module and get a forward function | `xhaiku.transform` |
| Container for initialized parameters and `forward` | `xhaiku.Bucket` |
| Grain-backed NumPy/NPY/NPZ data loading | `xhaiku.data.NumpyDataLoader` |
| Training loop with validation, metrics, and checkpointing | `xhaiku.training_tools.trainer` |
| Training configuration | `xhaiku.training_tools.TrainConfig` |
| Save and restore training state | `xhaiku.training_tools.Checkpoint` |
| Keras-like metric classes | `xhaiku.training_tools.Metric` and subclasses |

## A small example

```python
import jax
import jax.numpy as jnp
import haiku as hk

from xhaiku import transform


class MLP(hk.Module):
    def __call__(self, x):
        x = hk.Linear(128)(x)
        x = jax.nn.relu(x)
        return hk.Linear(10)(x)


rng = jax.random.PRNGKey(0)
model = transform(rng, input_shape=(1, 784))(MLP)

x = jnp.ones((32, 784))
logits = model.forward(x, params=model.params)
print(logits.shape)  # (32, 10)
```

## Project status

!!! note "Version 0.1.0"

    xhaiku is an early-stage project. The core model transformation, trainer,
    checkpoint format, and metric classes are implemented. The
    `distributed_trainer` function is a placeholder and raises
    `NotImplementedError`.

    The package is not currently published on PyPI; install it from source.

## Documentation map

- **Getting started** — installation, a first training run, and the repository
  layout.
- **Concepts** — the design behind `transform`, `Bucket`, the trainer, metrics,
  and checkpoints.
- **Guides** — task-oriented walkthroughs for training, resuming, custom
  metrics, and troubleshooting.
- **Examples** — complete, copyable programs.
- **Reference** — API signatures, configuration contracts, and type aliases.

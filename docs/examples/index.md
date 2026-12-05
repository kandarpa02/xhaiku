---
title: Examples
description: Complete xhaiku programs you can copy and run.
---

# Examples

Each example is a complete program. They use synthetic data so they run without
external datasets. Install Optax first:

```bash
python -m pip install optax
```

<div class="grid cards" markdown>

-   **[Basic MLP](basic-mlp.md)**

    ---

    Train a small classifier with training and validation loaders, accuracy,
    and epoch checkpoints.

-   **[Custom metric](custom-metric.md)**

    ---

    Add an F1 score metric to a binary classifier.

-   **[Resuming training](resume-training.md)**

    ---

    Load a saved checkpoint and continue training.

-   **[JAX transformations](jax-transformations.md)**

    ---

    Wrap a `Bucket.forward` function with `jax.jit`, `jax.vmap`, and
    `jax.grad`.

</div>

## Conventions

- Models are Haiku modules.
- Inputs are synthetic arrays created with `jax.random`.
- Loaders are re-iterable `NumpyDataLoader` pipelines backed by Grain.
- The first loader is training data; the second is validation data.
- Checkpoints are written under `./checkpoints`.

---
title: Getting started
description: Install xhaiku and train your first model.
---

# Getting started

New to xhaiku? Start with installation, then run the quick-start example. The
project-structure page explains where each part of the package lives.

<div class="grid cards" markdown>

-   **[Installation](installation.md)**

    ---

    Requirements, source installation, verification, and optional Optax setup.

-   **[Quick start](quickstart.md)**

    ---

    A complete model, optimizer, data loader, trainer, and metrics example.

-   **[Project structure](project-structure.md)**

    ---

    A map of the package and the responsibility of each module.

</div>

## Before you begin

xhaiku is a Python library built on JAX and Haiku. You should be comfortable
with:

- Defining Haiku modules as classes that subclass `hk.Module`.
- Creating JAX random keys with `jax.random.PRNGKey`.
- Writing a loss function that accepts parameters, a batch, and an apply
  function.

If those concepts are new, review the
[Haiku documentation](https://dm-haiku.readthedocs.io/) and the
[JAX documentation](https://docs.jax.dev/) first.

!!! warning "Install from source"

    xhaiku is not currently published on PyPI. The installation page uses a
    source checkout rather than `pip install xhaiku`.

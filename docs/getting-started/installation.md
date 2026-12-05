---
title: Installation
description: Install xhaiku from source and verify the installation.
---

# Installation

xhaiku is distributed as a Python package in the
[kandarpa02/xhaiku](https://github.com/kandarpa02/xhaiku) repository. It is not
currently published on PyPI, so install it from a source checkout.

## Requirements

| Requirement | Version |
| --- | --- |
| Python | 3.11 or newer |
| JAX | 0.10.2 (pinned by xhaiku) |
| dm-haiku | 0.0.16 (pinned by xhaiku) |
| NumPy | 2.3.5 (pinned by xhaiku) |
| Grain | 0.2.19 (pinned by xhaiku) |
| tqdm | 4.70.1 (pinned by xhaiku) |

The pinned JAX and NumPy releases require Python 3.11 or newer. JAX selects
available CPUs, GPUs, or TPUs according to the JAX build you install.

## Install from source

```bash
git clone https://github.com/kandarpa02/xhaiku.git
cd xhaiku
python -m venv .venv
```

Activate the virtual environment:

=== "Windows"

    ```powershell
    .venv\Scripts\Activate.ps1
    ```

=== "macOS / Linux"

    ```bash
    source .venv/bin/activate
    ```

Then install the package in editable mode:

```bash
python -m pip install --upgrade pip
python -m pip install -e .
```

Editable mode means changes to the `xhaiku` package are picked up without
reinstalling.

## Install Optax for the examples

The trainer accepts any optimizer object that provides `.init()` and
`.update()`. The documentation examples use
[Optax](https://optax.readthedocs.io/), which is **not** a declared xhaiku
dependency:

```bash
python -m pip install optax
```

## Verify the installation

```python
import xhaiku

print(xhaiku.__version__)  # 0.1.0
print(xhaiku.__author__)   # Kandarpa Sarkar
```

You can also confirm that the public objects import correctly:

```python
from xhaiku import Bucket, Checkpoint, transform
from xhaiku.training_tools import Accuracy, TrainConfig, trainer

print(transform, Bucket, Checkpoint, trainer, TrainConfig, Accuracy)
```

## Dependency notes

- xhaiku pins `jax==0.10.2`, `dm-haiku==0.0.16`, `numpy==2.3.5`,
  `grain==0.2.19`, and `tqdm==4.70.1` in `pyproject.toml`. Grain powers
  `NumpyDataLoader`; tqdm renders optional training progress bars.
- If you need a specific JAX accelerator build, install the matching JAX
  distribution for your platform before installing xhaiku, or adjust the
  dependency resolution for your environment.
- xhaiku does not declare Optax or a plotting library. Add those separately
  when your project needs them.

## Troubleshooting installation

**`No matching distribution found` for JAX or NumPy**

Check your Python version. The pinned releases require Python 3.11 or newer.

**`ImportError: cannot import name ...`**

Make sure the virtual environment is active and that you installed the package
from the repository root, where `pyproject.toml` lives.

**JAX does not see a GPU or TPU**

JAX handles device discovery. Verify the installed JAX build with:

```python
import jax
print(jax.devices())
```

See the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html)
for accelerator-specific wheels.

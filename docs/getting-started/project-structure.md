---
title: Project structure
description: A map of the xhaiku package.
---

# Project structure

The repository is intentionally small. The public API lives in the `xhaiku`
package; the documentation site is generated from `docs/`.

```text
xhaiku/
├── xhaiku/
│   ├── __init__.py
│   ├── base.py
│   ├── typing.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── loader.py
│   └── training_tools/
│       ├── __init__.py
│       ├── checkpoint.py
│       ├── metrics.py
│       └── trainer.py
├── docs/
│   ├── index.md
│   ├── getting-started/
│   ├── concepts/
│   ├── guides/
│   ├── examples/
│   ├── reference/
│   ├── assets/
│   └── stylesheets/
├── mkdocs.yml
├── requirements-docs.txt
├── pyproject.toml
└── README.md
```

## Module responsibilities

| Path | Responsibility |
| --- | --- |
| `xhaiku/__init__.py` | Exports `transform`, `Bucket`, and `Checkpoint`; defines `__version__` and `__author__`. |
| `xhaiku/base.py` | Implements `transform` and the `Bucket` dataclass. |
| `xhaiku/typing.py` | Type aliases for JAX, Haiku, and PyTree values. |
| `xhaiku/data/loader.py` | Grain-backed NumPy, NPY, and NPZ dataloader with JAX batch transforms. |
| `xhaiku/training_tools/__init__.py` | Exports the trainer, checkpoint, configuration, and metric classes. |
| `xhaiku/training_tools/trainer.py` | Implements `TrainConfig`, `trainer`, and the unimplemented `distributed_trainer`. |
| `xhaiku/training_tools/checkpoint.py` | Implements the `Checkpoint` dataclass and its save/load methods. |
| `xhaiku/training_tools/metrics.py` | Implements `Metric` and the built-in metric classes. |

## Public import paths

```python
# Top-level exports
from xhaiku import Bucket, Checkpoint, transform

# Data loading
from xhaiku.data import NumpyDataLoader

# Training utilities
from xhaiku.training_tools import (
    Accuracy,
    AUC,
    BinaryAccuracy,
    CategoricalAccuracy,
    Checkpoint,
    Mean,
    MeanAbsoluteError,
    MeanSquaredError,
    Metric,
    Precision,
    Recall,
    TopKAccuracy,
    TrainConfig,
    distributed_trainer,
    trainer,
)

# Type aliases
from xhaiku.typing import PyTree, Transformed, d_type, haiku_model, rngtype
```

## Documentation files

| Path | Purpose |
| --- | --- |
| `mkdocs.yml` | MkDocs configuration, Material theme, navigation, and Markdown extensions. |
| `requirements-docs.txt` | Pinned documentation build dependencies. |
| `.github/workflows/deploy.yml` | Builds the site and deploys it to GitHub Pages. |
| `docs/` | Markdown source for the documentation site. |
| `docs/stylesheets/extra.css` | Small visual overrides for the Material theme. |

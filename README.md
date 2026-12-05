# xhaiku

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![JAX 0.10.2](https://img.shields.io/badge/JAX-0.10.2-brightgreen.svg)](https://github.com/google/jax)
[![Haiku 0.0.16](https://img.shields.io/badge/Haiku-0.0.16-brightgreen.svg)](https://github.com/deepmind/dm-haiku)

A high-level, hassle-free machine learning library built on top of DeepMind's Haiku. **xhaiku** simplifies neural network training by abstracting away boilerplate code, providing intuitive APIs for model transformation, checkpoint management, and training loops.

## Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Architecture](#architecture)
- [API Reference](#api-reference)
  - [Core Module](#core-module)
  - [Training Tools](#training-tools)
    - [Trainer](#trainer)
    - [Metrics](#metrics)
  - [Data Loading](#data-loading)
- [Examples](#examples)
- [Documentation](#documentation)
- [Contributing](#contributing)
- [License](#license)

## Features

- **Simplified Model Transformation**: Effortless conversion of Haiku modules to transformed functions with automatic parameter initialization
- **High-Level Training Loop**: Comprehensive trainer that handles training loops, metrics computation, and checkpointing automatically
- **Grain-Backed Data Loading**: NumPy, NPY, and NPZ sources with deterministic shuffling, batching, prefetching, and JIT-compiled JAX batch transforms
- **Comprehensive Metrics System**: Keras-like metric classes for tracking accuracy, loss, and custom metrics during training
- **Checkpoint Management**: Built-in checkpoint saving and loading with optimizer and scheduler state persistence
- **Type Safety**: Comprehensive type annotations using JAX and Haiku types
- **JAX Integration**: Full compatibility with JAX transformations (jit, vmap, grad)
- **Flexible Training State**: Support for custom optimizer states and application-specific checkpoint data
- **Minimal Boilerplate**: Write neural network code without managing initialization, apply functions, or training loops separately

## Installation

### From PyPI

xhaiku is not currently published on PyPI. Use the source installation below.

### From Source

Clone the repository and install in development mode:

```bash
git clone https://github.com/kandarpa02/xhaiku.git
cd xhaiku
pip install -e .
```

### Dependencies

- **JAX** 0.10.2 - Composable transformations for numerical computing
- **dm-haiku** 0.0.16 - Functional API for neural networks
- **NumPy** 2.3.5 - Numerical computing
- **Grain** 0.2.19 - Deterministic, high-performance data pipelines

These will be automatically installed with xhaiku.

## Quick Start

### Basic Model Initialization and Training

```python
import jax
import jax.numpy as jnp
import haiku as hk
import optax
from xhaiku import transform
from xhaiku.data import NumpyDataLoader
from xhaiku.training_tools import trainer, TrainConfig, Checkpoint, Accuracy

# Define your Haiku model
class SimpleNet(hk.Module):
    def __call__(self, x):
        x = hk.Linear(128)(x)
        x = jax.nn.relu(x)
        x = hk.Linear(10)(x)
        return x

# Initialize the model
rng = jax.random.PRNGKey(42)
init_fn = transform(rng, input_shape=(1, 784))
model = init_fn(SimpleNet)

# Setup training
optimizer = optax.adam(learning_rate=1e-3)

# Define the complete loss; the loss owns the model invocation.
def train_fn(params, batch, *, is_training=True):
    x, y = batch
    logits = model.forward(x, params=params)
    loss = jnp.mean(
        optax.softmax_cross_entropy_with_integer_labels(logits, y)
    )
    return loss, {"predictions": logits}

# Create a Grain-backed, re-iterable data loader
train_loader = NumpyDataLoader(
    (jnp.ones((3200, 784)), jnp.zeros((3200,), dtype=jnp.int32)),
    batch_size=32,
    shuffle=True,
    seed=42,
    drop_remainder=True,
).to_jax()

# Create checkpoint and train
initial_checkpoint = Checkpoint(
    params=model.params,
    optimizer_state=optimizer.init(model.params),
)

config = TrainConfig(num_epochs=3, checkpoint_dir="./checkpoints")

result = trainer(
    train_fn,
    optimizer,
    [train_loader],
    checkpoint=initial_checkpoint,
    config=config,
    metrics=[Accuracy(name="accuracy")]
)

print(f"Training completed! Final epoch: {result.epoch}")
```

### Checkpoint Management

```python
from xhaiku.training_tools import Checkpoint

# Create a checkpoint
checkpoint = Checkpoint(
    params=model.params,
    optimizer_state=optimizer_state,
    scheduler_state=scheduler_state,
    step=1000,
    epoch=5,
    extras={"learning_rate": 1e-3},
    metadata={"model_version": "v1.0"}
)

# Save checkpoint
path = checkpoint.save("./checkpoints")
print(f"Checkpoint saved to {path}")

# Load checkpoint
restored = Checkpoint.load(path)
print(f"Restored from epoch {restored.epoch}, step {restored.step}")
```

## Architecture

xhaiku follows a modular design with three main components:

### 1. Core Module (`xhaiku/base.py`)

Provides the central `transform` function that bridges Haiku and JAX:

- **Bucket**: A simple data class holding initialized parameters and a forward function
- **transform**: Wraps Haiku's transform API with automatic parameter initialization

```
User Code (Haiku Module)
        ↓
    transform()
        ↓
    Bucket (params + forward function)
        ↓
   Apply function with JAX
```

### 2. Training Tools (`xhaiku/training_tools/`)

Comprehensive utilities for managing training workflows:

- **Trainer**: High-level training loop with automatic metrics computation and checkpointing
- **Checkpoint**: Comprehensive checkpoint management with flexible state tracking
- **Metrics**: Keras-like metric classes for tracking training progress
  - Classification: Accuracy, BinaryAccuracy, TopKAccuracy, Precision, Recall, AUC
  - Regression: Mean, MeanSquaredError, MeanAbsoluteError
  - Custom: Extend `Metric` base class for custom metrics

```
User Code
    ↓
  trainer() ← Handles:
    ├─ Training loop
    ├─ Metrics computation
    ├─ Validation
    ├─ Checkpointing
    └─ Progress logging
    ↓
Checkpoint (Final state)
```

### 3. Data Loading (`xhaiku/data/`)

`NumpyDataLoader` uses [Grain](https://github.com/google/grain) to build lazy,
re-iterable pipelines that yield `(x, y)` batches directly compatible with the
trainer:

```python
from xhaiku.data import NumpyDataLoader

# NumPy array pairs
loader = NumpyDataLoader((x_arr, y_arr), batch_size=32)

# Two NPY files, optionally memory-mapped
loader = NumpyDataLoader.from_npy(
    "train_x.npy", "train_y.npy", batch_size=32, mmap=True
)

# One NPZ archive; defaults to x/y members
loader = NumpyDataLoader.from_npz("train.npz", batch_size=32)

# Custom NPZ member names
loader = NumpyDataLoader.from_npz(
    "train.npz", keys=("images", "labels"), batch_size=32
)

# Deterministic shuffling, fixed shapes, host prefetching, and JAX arrays
train_loader = NumpyDataLoader(
    (x_arr, y_arr),
    batch_size=128,
    shuffle=True,
    seed=42,
    drop_remainder=True,
    num_threads=4,
    prefetch_buffer_size=8,
).to_jax()
```

Every `for batch in loader` starts one epoch. For a multi-epoch sequence:

```python
for x, y in train_loader.epochs(5):
    ...
```

Host-side sample transforms run before batching:

```python
loader = loader.map(lambda sample: (sample[0] / 255.0, sample[1]))
```

Pure JAX batch transforms can be JIT-compiled with `.jax_map()`:

```python
def normalize_batch(batch):
    x, y = batch
    return (x - x.mean()) / (x.std() + 1e-6), y

loader = loader.jax_map(normalize_batch)  # jit=True by default
```

Stochastic transforms accept a derived key:

```python
def add_noise(batch, key):
    x, y = batch
    return x + 0.01 * jax.random.normal(key, x.shape), y

loader = loader.jax_map(add_noise, key=jax.random.PRNGKey(42))
```

Only the numerical batch function is JIT-compiled. File I/O, iterator state,
shuffling, batching, and prefetching remain host-side. Use `drop_remainder=True`
to keep JIT input shapes static. See the
[data-loading guide](https://kandarpa02.github.io/xhaiku/guides/data-loading/)
for performance options and platform limitations.

### 4. Type System (`xhaiku/typing.py`)

Common type aliases for improved code clarity:

- `Transformed`: Union type for transformed functions and parameter dictionaries
- `haiku_model`: Type alias for Haiku Module classes
- `rngtype`: JAX random key type
- `d_type`: NumPy/JAX dtype type
- `PyTree`: Recursive type alias for JAX PyTree structures

## API Reference

### Core Module

#### `transform(rng, input_shape, dtype=None)`

Creates and initializes a Haiku model transformation with automatic parameter initialization.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `rng` | `jax.Array` | JAX random key for parameter initialization |
| `input_shape` | `Sequence[int]` | Shape of the dummy input for initialization (excluding batch dim recommended) |
| `dtype` | `Optional[jnp.dtype]` | Data type of dummy input (default: JAX default) |

**Returns:**

A setup callable. When called with a Haiku module class, it returns a `Bucket` instance with initialized parameters and forward function.

**Return Callable Signature:**

```python
setup_fn(module: haiku_model) -> Bucket
```

**Raises:**

- `ValueError`: If `rng` is not a JAX array

**Example:**

```python
# Step 1: Create the setup function
rng = jax.random.PRNGKey(0)
init = transform(rng, input_shape=(784,), dtype=jnp.float32)

# Step 2: Use it to initialize a model (returns Bucket)
model = init(MyModel)  # model is a Bucket with .params and .forward
```

#### `Bucket`

A dataclass containing model state and the forward function.

**Attributes:**

| Attribute | Type | Description |
|-----------|------|-------------|
| `params` | `dict` | Model parameters (PyTree) |
| `forward` | `Callable` | Function to apply the model |

**Example:**

```python
output = model.forward(input_data, params=model.params)
```

### Training Tools

#### `trainer()`

High-level training loop that handles the complexity of training, allowing users to focus on model and loss functions.

**Signature:**

```python
trainer(
    train_fn: Callable,
    optimizer,
    dataloaders: List[Iterable],
    checkpoint: Checkpoint,
    config: Optional[TrainConfig] = None,
    metrics: Optional[List[Metric]] = None,
    val_fn: Optional[Callable] = None,
    train_static_argnames=("is_training",),
    train_static_kwargs=None,
    val_static_argnames=None,
    val_static_kwargs=None,
) -> Checkpoint
```

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `train_fn` | `Callable` | Training function: `(params, batch, *, is_training=True) -> loss` or `(loss, predictions)` |
| `val_fn` | `Callable or None` | Optional validation function; defaults to reusing `train_fn` |
| `train_static_argnames` | `Iterable[str]` | JIT-static training arguments; defaults to `("is_training",)` |
| `train_static_kwargs` | `Mapping` | Values for additional static training arguments |
| `val_static_argnames` | `Iterable[str] or None` | Validation static arguments; defaults to training settings |
| `val_static_kwargs` | `Mapping or None` | Validation static values; defaults to training settings |
| `optimizer` | Optax optimizer | Optimizer instance with `.init()` and `.update()` methods |
| `dataloaders` | `List[Iterable]` | `[train_loader, val_loader, ...]` - re-iterable batch containers, not loader functions |
| `checkpoint` | `Checkpoint` | Initial checkpoint with params and optimizer state |
| `config` | `TrainConfig` | Training configuration (epochs, logging, checkpoints) |
| `metrics` | `List[Metric]` | Optional list of metrics to track during training |

The training step compiles the model call, loss, gradients, and optimizer
updates in one JIT. Validation uses a separate JIT. `val_fn=None` reuses
`train_fn` for validation; supply a separate function when training and
validation behavior differ:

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
    train_static_argnames=None,
    val_static_argnames=None,
)
```

Training and validation static options are independent. Omitted validation
settings inherit the corresponding training settings. If `is_training` is
listed in the relevant static names, it is automatically `True` for training
and `False` for validation.

**Returns:**

- `Checkpoint` - Final checkpoint with trained parameters, metrics history, and metadata

**Example:**

```python
from xhaiku.training_tools import trainer, TrainConfig, Checkpoint, Accuracy
import optax

# Define metrics
metrics = [
    Accuracy(name="accuracy"),
]

# Setup training
config = TrainConfig(
    num_epochs=10,
    log_interval=10,
    checkpoint_interval=1,
    checkpoint_dir="./checkpoints"
)

initial_checkpoint = Checkpoint(
    params=model.params,
    optimizer_state=optimizer.init(model.params),
)

# Train
result_checkpoint = trainer(
    train_fn,
    optimizer,
    [train_loader, val_loader],
    checkpoint=initial_checkpoint,
    config=config,
    metrics=metrics
)

# Access results
print(f"Final epoch: {result_checkpoint.epoch}")
print(f"Total steps: {result_checkpoint.step}")
for epoch_data in result_checkpoint.extras["metrics_history"]:
    print(f"Epoch {epoch_data['epoch']}: "
          f"train_loss={epoch_data['train_loss']:.4f}, "
          f"val_loss={epoch_data['val_loss']:.4f}")
```

#### `TrainConfig`

Configuration dataclass for training hyperparameters.

**Attributes:**

| Attribute | Type | Default | Description |
|-----------|------|---------|-------------|
| `num_epochs` | `int` | `10` | Number of training epochs |
| `log_interval` | `int` | `10` | Logging frequency (every N steps) |
| `checkpoint_interval` | `int` | `1` | Checkpoint saving frequency (every N epochs) |
| `checkpoint_dir` | `Optional[str]` | `None` | Directory to save checkpoints |

#### `Checkpoint`

A comprehensive checkpoint container for saving and resuming training runs.

**Attributes:**

| Attribute | Type | Default | Description |
|-----------|------|---------|-------------|
| `params` | `PyTree` | Required | Model parameters |
| `optimizer_state` | `PyTree \| None` | `None` | Optimizer state (if applicable) |
| `scheduler_state` | `PyTree \| None` | `None` | Learning rate scheduler state |
| `step` | `int` | `0` | Current training step |
| `epoch` | `int` | `0` | Current epoch number |
| `extras` | `dict` | `{}` | Application-specific data (e.g., metrics history) |
| `metadata` | `dict` | `{}` | Descriptive metadata |

**Methods:**

##### `update(**kwargs)`

Update one or more checkpoint fields.

```python
checkpoint.update(
    params=new_params,
    step=1001,
    epoch=5
)
```

##### `to_dict()`

Convert checkpoint to dictionary representation.

```python
checkpoint_dict = checkpoint.to_dict()
```

##### `save(directory)`

Save checkpoint as a compressed pickle archive.

**Parameters:**

- `directory` (str | Path): Directory to save checkpoint

**Returns:**

- Path to saved checkpoint file (format: `epoch_XXXX.zip`)

**Example:**

```python
path = checkpoint.save("./checkpoints")
# Creates: ./checkpoints/epoch_0005.zip
```

##### `load(path)` [classmethod]

Load a checkpoint from disk.

**Parameters:**

- `path` (str | Path): Path to checkpoint file

**Returns:**

- Restored `Checkpoint` instance

**Example:**

```python
checkpoint = Checkpoint.load("./checkpoints/epoch_0005.zip")
```

#### Metrics

xhaiku provides a Keras-like metrics system for tracking training and validation metrics.

##### `Metric` (Base Class)

Abstract base class for all metrics. Implement this to create custom metrics.

**Methods:**

```python
class Metric(ABC):
    def update(self, *args, **kwargs) -> None:
        """Update metric with new data."""
        pass
    
    def result(self) -> float:
        """Get current metric value."""
        pass
    
    def reset_state(self) -> None:
        """Reset internal state."""
        pass
```

**Example Custom Metric:**

```python
from xhaiku.training_tools import Metric
import jax.numpy as jnp

class CustomMetric(Metric):
    def __init__(self, name="custom"):
        super().__init__(name)
        self.total = 0.0
        self.count = 0
    
    def update(self, values):
        self.total += float(jnp.sum(values))
        self.count += len(values)
    
    def result(self):
        return self.total / self.count if self.count > 0 else 0.0
    
    def reset_state(self):
        self.total = 0.0
        self.count = 0
```

##### Classification Metrics

**`Accuracy`** - Multi-class classification accuracy

```python
metric = Accuracy(name="accuracy")
metric.update(logits, targets)  # logits: (batch, num_classes) or class indices
accuracy = metric.result()  # float between 0 and 1
```

**`BinaryAccuracy`** - Binary classification with configurable threshold

```python
metric = BinaryAccuracy(threshold=0.5, name="binary_accuracy")
metric.update(predictions, targets)  # predictions: probabilities, targets: 0/1
accuracy = metric.result()
```

**`CategoricalAccuracy`** - Alias for Accuracy for clarity with categorical targets

```python
metric = CategoricalAccuracy(name="cat_accuracy")
```

**`TopKAccuracy`** - Top-K accuracy (useful for large label sets)

```python
metric = TopKAccuracy(k=5, name="top_5_accuracy")
metric.update(logits, targets)  # logits: (batch, num_classes)
top_5_acc = metric.result()
```

**`Precision`** - Binary classification precision (TP / (TP + FP))

```python
metric = Precision(threshold=0.5, name="precision")
metric.update(predictions, targets)
precision = metric.result()
```

**`Recall`** - Binary classification recall (TP / (TP + FN))

```python
metric = Recall(threshold=0.5, name="recall")
metric.update(predictions, targets)
recall = metric.result()
```

**`AUC`** - Area Under the ROC Curve

```python
metric = AUC(name="auc")
metric.update(predictions, targets)  # predictions: probabilities, targets: 0/1
auc = metric.result()
```

##### Regression Metrics

**`Mean`** - Running mean of values

```python
metric = Mean(name="loss")
metric.update(loss_value)
mean_value = metric.result()
```

**`MeanSquaredError`** - MSE between predictions and targets

```python
metric = MeanSquaredError(name="mse")
metric.update(predictions, targets)
mse = metric.result()
```

**`MeanAbsoluteError`** - MAE between predictions and targets

```python
metric = MeanAbsoluteError(name="mae")
metric.update(predictions, targets)
mae = metric.result()
```

### Training Tools

### Type System

All type definitions are in `xhaiku.typing`:

```python
from xhaiku.typing import Transformed, haiku_model, rngtype, d_type, PyTree

# Type annotations for your code
def my_function(model: haiku_model, params: PyTree) -> PyTree:
    pass
```

## Examples

### Example 1: Training with Metrics

```python
import jax
import jax.numpy as jnp
import haiku as hk
import optax
from xhaiku import transform, Bucket
from xhaiku.data import NumpyDataLoader
from xhaiku.training_tools import trainer, TrainConfig, Checkpoint, Accuracy

# Define model
class MLP(hk.Module):
    def __call__(self, x):
        for hidden_size in [256, 128]:
            x = hk.Linear(hidden_size)(x)
            x = jax.nn.relu(x)
        x = hk.Linear(10)(x)
        return x

# Initialize model
rng = jax.random.PRNGKey(42)
init_fn = transform(rng, input_shape=(784,))
model = init_fn(MLP)

# Setup optimizer
optimizer = optax.adam(learning_rate=1e-3)

# Define the complete loss; the loss owns the model invocation.
def train_fn(params, batch, *, is_training=True):
    x, y = batch
    logits = model.forward(x, params=params)
    loss = jnp.mean(
        optax.softmax_cross_entropy_with_integer_labels(logits, y)
    )
    return loss, {"predictions": logits}

# Create Grain-backed, re-iterable data loaders
train_loader = NumpyDataLoader(
    (jnp.ones((3200, 784)), jnp.zeros((3200,), dtype=jnp.int32)),
    batch_size=32,
    shuffle=True,
    seed=42,
    drop_remainder=True,
).to_jax()

val_loader = NumpyDataLoader(
    (jnp.ones((640, 784)), jnp.zeros((640,), dtype=jnp.int32)),
    batch_size=32,
).to_jax()

# Setup training
config = TrainConfig(
    num_epochs=5,
    log_interval=10,
    checkpoint_interval=1,
    checkpoint_dir="./checkpoints"
)

# Create metrics
metrics = [
    Accuracy(name="accuracy"),
]

# Create initial checkpoint
initial_checkpoint = Checkpoint(
    params=model.params,
    optimizer_state=optimizer.init(model.params),
)

# Train
result_checkpoint = trainer(
    train_fn,
    optimizer,
    [train_loader, val_loader],
    checkpoint=initial_checkpoint,
    config=config,
    metrics=metrics
)

# Access training history
print("Training History:")
for epoch_data in result_checkpoint.extras["metrics_history"]:
    print(f"Epoch {epoch_data['epoch']}: "
          f"train_loss={epoch_data['train_loss']:.4f}, "
          f"val_loss={epoch_data['val_loss']:.4f}, "
          f"train_accuracy={epoch_data.get('train_accuracy', 0):.4f}, "
          f"val_accuracy={epoch_data.get('val_accuracy', 0):.4f}")
```

**Console Output:**
```
================================================================================
Training Started: 2026-08-14 14:32:45
Total Epochs: 5
Resuming from Epoch: 0, Step: 0
Tracking Metrics: accuracy, loss
================================================================================

[Epoch 1/5] Step 10 | Train Loss: 0.512345 | accuracy: 0.125000 | loss: 0.512345

[Epoch 1/5] Train Loss: 0.456789 | Val Loss: 0.523456 | train_accuracy: 0.150000 | train_loss: 0.456789 | val_accuracy: 0.120000 | val_loss: 0.523456 | Time: 1.23s | (14:32:45)
✓ Checkpoint saved: ./checkpoints/epoch_0001.zip
--------------------------------------------------------------------------------
...
================================================================================
Training Completed: 2026-08-14 14:32:50
Total Steps: 500
================================================================================
```

### Example 2: Resuming Training from Checkpoint

```python
from pathlib import Path
from xhaiku.training_tools import Checkpoint, trainer, TrainConfig

# Load checkpoint
checkpoint_path = Path("./checkpoints/epoch_0003.zip")
resumed_checkpoint = Checkpoint.load(checkpoint_path)

print(f"Resuming from epoch {resumed_checkpoint.epoch}, step {resumed_checkpoint.step}")

# Continue training
config = TrainConfig(
    num_epochs=10,  # Total target: train through epoch 10
    checkpoint_dir="./checkpoints"
)

result_checkpoint = trainer(
    train_fn,
    optimizer,
    [train_loader, val_loader],
    checkpoint=resumed_checkpoint,
    config=config,
    metrics=metrics
)

print(f"Finished at epoch {result_checkpoint.epoch}")
```

### Example 3: Custom Training Metrics

```python
from xhaiku.training_tools import Metric
import jax.numpy as jnp

class F1Score(Metric):
    """Custom F1 Score metric."""
    
    def __init__(self, threshold=0.5, name="f1_score"):
        super().__init__(name)
        self.threshold = threshold
        self.tp = 0
        self.fp = 0
        self.fn = 0
    
    def update(self, predictions, targets):
        predictions = jnp.asarray(predictions).flatten()
        targets = jnp.asarray(targets).flatten()
        
        # Threshold predictions
        pred_binary = jnp.where(predictions >= self.threshold, 1, 0)
        
        # Update counts
        self.tp += int(jnp.sum((pred_binary == 1) & (targets == 1)))
        self.fp += int(jnp.sum((pred_binary == 1) & (targets == 0)))
        self.fn += int(jnp.sum((pred_binary == 0) & (targets == 1)))
    
    def result(self):
        if self.tp + self.fp + self.fn == 0:
            return 0.0
        precision = self.tp / (self.tp + self.fp) if (self.tp + self.fp) > 0 else 0.0
        recall = self.tp / (self.tp + self.fn) if (self.tp + self.fn) > 0 else 0.0
        if precision + recall == 0:
            return 0.0
        return 2 * (precision * recall) / (precision + recall)
    
    def reset_state(self):
        self.tp = 0
        self.fp = 0
        self.fn = 0

# Use custom metric
custom_metrics = [
    F1Score(name="f1_score"),
    Accuracy(name="accuracy"),
]

result_checkpoint = trainer(
    train_fn,
    optimizer,
    [train_loader, val_loader],
    checkpoint=initial_checkpoint,
    config=config,
    metrics=custom_metrics
)
```

### Example 4: Simple MLP Training Setup (Legacy)

## Advanced Usage

### Combining with JAX Transformations

xhaiku works seamlessly with JAX transformations:

```python
# Vectorize training across batch dimension
@jax.vmap
def vectorized_loss(params, x, y):
    logits = model.forward(x, params=params)
    return jnp.mean((logits - y) ** 2)

# Compile with jit
@jax.jit
def jitted_forward(x, params):
    return model.forward(x, params=params)
```

### Using Custom Schedulers

```python
from functools import partial

# Create a learning rate schedule
schedule_fn = optax.exponential_decay(
    init_value=1e-3,
    transition_steps=1000,
    decay_rate=0.96
)

# Store in checkpoint
scheduler_state = {"step": 0}

checkpoint = Checkpoint(
    params=model.params,
    optimizer_state=opt_state,
    scheduler_state=scheduler_state,
    step=1000
)
```

## Documentation

The documentation site is built with [MkDocs](https://www.mkdocs.org/) and
[Material for MkDocs](https://squidfunk.github.io/mkdocs-material/), and is
published to GitHub Pages:

**https://kandarpa02.github.io/xhaiku/**

### Preview locally

Install the documentation dependencies and start the live-reloading server:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-docs.txt
mkdocs serve
```

Open <http://127.0.0.1:8000/>. The site rebuilds when files under `docs/`
change.

### Build strictly

```bash
mkdocs build --strict
```

Strict mode fails on broken internal links, missing navigation targets, and
other warnings. Run it before opening a pull request.

### Contributing to the documentation

- Markdown sources live in `docs/`.
- Navigation and theme settings live in `mkdocs.yml`.
- Add every new page to the `nav` section in `mkdocs.yml`.
- Link between pages with relative paths, for example
  `../concepts/checkpoints.md`.
- Do not document behavior that is not implemented in the source code.
- Keep code examples copyable and self-contained.

### Deployment

The workflow at `.github/workflows/deploy.yml` builds the site with
`mkdocs build --strict` and deploys it using the official GitHub Pages
deployment actions. It runs on every push to `main` and can also be started
manually from the Actions tab.

To enable publishing, open **Settings → Pages** and set **Source** to
**GitHub Actions**. No `gh-pages` branch or local deployment command is needed.
If the workflow ran before Pages was enabled, re-run the “Deploy documentation”
workflow once.

## Contributing

Contributions are welcome! Please follow these guidelines:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes and update the documentation if the public API changes
4. Commit your changes (`git commit -m 'Add amazing feature'`)
5. Push to the branch (`git push origin feature/amazing-feature`)
6. Open a Pull Request

### Development Setup

```bash
# Install the package in editable mode
pip install -e .

# Install the documentation toolchain
pip install -r requirements-docs.txt

# Preview the documentation
mkdocs serve

# Verify the documentation build
mkdocs build --strict
```

# Install the test dependencies and run tests
pip install -r requirements-dev.txt
python -m pytest tests -q

## Troubleshooting

### Common Issues

**Issue: "rng has to be jax.Array"**
- Ensure you're passing a JAX random key created with `jax.random.PRNGKey(seed)`

**Issue: Shape mismatch during initialization**
- Verify `input_shape` matches your model's expected dummy input, including any leading batch dimension your model requires

**Issue: Checkpoint loading fails**
- Ensure the checkpoint file path is correct and the file exists
- Verify the file is a valid xhaiku checkpoint (created with `Checkpoint.save()`)

**Issue: `TypeError: 'function' object is not iterable`**
- Pass a `NumpyDataLoader` or another re-iterable source of batches, not a loader function
- A generator object is exhausted after one epoch; use `NumpyDataLoader` for re-iterable epochs

**Issue: Metrics not appearing in console output**
- Ensure metrics are passed as a list: `metrics=[Accuracy(), ...]`
- Verify your batch format matches expectations (dict with `x`/`y` keys or tuple `(x, y)`)
- Check that dataloaders contain batches in the expected format

**Issue: Training doesn't use GPU/TPU**
- JAX handles device placement automatically
- Verify JAX recognizes your device: `jax.devices()` or `jax.device_count()`
- Check environment variables: `XLA_FLAGS`, `CUDA_VISIBLE_DEVICES`, etc.

**Issue: Validation metrics are None**
- Provide both train and validation loaders: `dataloaders=[train_loader, val_loader]`
- Ensure the validation loader is not empty and contains proper batches

**Issue: Memory usage is high during training**
- Reduce batch size in your dataloaders
- Reduce checkpoint saving frequency (`checkpoint_interval`)
- Reduce model size; xhaiku does not implement model parallelism or gradient checkpointing

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use xhaiku in your research, please cite:

```bibtex
@software{xhaiku2026,
  title={xhaiku: Hassle-Free Machine Learning with Haiku},
  author={Sarkar, Kandarpa},
  year={2026},
  url={https://github.com/kandarpa02/xhaiku}
}
```

## Acknowledgments

- DeepMind's [Haiku](https://github.com/deepmind/dm-haiku) team for the excellent neural network library
- Google's [JAX](https://github.com/google/jax) team for the powerful array computation framework

---

**Made with ❤️ for the machine learning community**

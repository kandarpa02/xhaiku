# xhaiku

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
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
  - [Type System](#type-system)
- [Examples](#examples)
- [Contributing](#contributing)
- [License](#license)

## Features

- **Simplified Model Transformation**: Effortless conversion of Haiku modules to transformed functions with automatic parameter initialization
- **High-Level Training Loop**: Comprehensive trainer that handles training loops, metrics computation, and checkpointing automatically
- **Comprehensive Metrics System**: Keras-like metric classes for tracking accuracy, loss, and custom metrics during training
- **Checkpoint Management**: Built-in checkpoint saving and loading with support for optimizer and scheduler states
- **Type Safety**: Comprehensive type annotations using JAX and Haiku types
- **JAX Integration**: Full compatibility with JAX transformations (jit, vmap, grad)
- **Flexible Training State**: Support for custom optimizer states, learning rate schedulers, and application-specific metadata
- **Minimal Boilerplate**: Write neural network code without managing initialization, apply functions, or training loops separately

## Installation

### From PyPI (when published)

```bash
pip install xhaiku
```

### From Source

Clone the repository and install in development mode:

```bash
git clone https://github.com/yourusername/xhaiku.git
cd xhaiku
pip install -e .
```

### Dependencies

- **JAX** 0.10.2 - Composable transformations for numerical computing
- **dm-haiku** 0.0.16 - Functional API for neural networks
- **NumPy** 2.3.5 - Numerical computing

These will be automatically installed with xhaiku.

## Quick Start

### Basic Model Initialization and Training

```python
import jax
import jax.numpy as jnp
import haiku as hk
import optax
from xhaiku import transform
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

# Define loss function
def loss_fn(params, batch, apply_fn):
    x, y = batch
    logits = apply_fn(x, params=params)
    return jnp.mean((logits - y) ** 2)

# Create data loaders
def train_loader():
    for _ in range(100):
        yield (jnp.ones((32, 784)), jnp.zeros((32, 10)))

# Create checkpoint and train
initial_checkpoint = Checkpoint(
    params=model.params,
    optimizer_state=optimizer.init(model.params),
)

config = TrainConfig(num_epochs=3, checkpoint_dir="./checkpoints")

result = trainer(
    model.forward,
    loss_fn,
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

### 3. Type System (`xhaiku/typing.py`)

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
    model_apply: Callable,
    loss_fn: Callable,
    optimizer,
    dataloaders: List[Callable],
    checkpoint: Checkpoint,
    config: Optional[TrainConfig] = None,
    metrics: Optional[List[Metric]] = None,
) -> Checkpoint
```

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `model_apply` | `Callable` | JIT-compiled model forward function |
| `loss_fn` | `Callable` | Loss function: `(params, batch, apply_fn) -> loss` |
| `optimizer` | Optax optimizer | Optimizer instance with `.init()` and `.update()` methods |
| `dataloaders` | `List[Callable]` | `[train_loader, val_loader, ...]` - each yields batches |
| `checkpoint` | `Checkpoint` | Initial checkpoint with params and optimizer state |
| `config` | `TrainConfig` | Training configuration (epochs, logging, checkpoints) |
| `metrics` | `List[Metric]` | Optional list of metrics to track during training |

**Returns:**

- `Checkpoint` - Final checkpoint with trained parameters, metrics history, and metadata

**Example:**

```python
from xhaiku.training_tools import trainer, TrainConfig, Checkpoint, Accuracy, Mean
import optax

# Define metrics
metrics = [
    Accuracy(name="accuracy"),
    Mean(name="loss"),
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
    model.forward,
    loss_fn,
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
from xhaiku.training_tools import trainer, TrainConfig, Checkpoint, Accuracy, Mean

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

# Define loss function
def loss_fn(params, batch, apply_fn):
    x, y = batch
    logits = apply_fn(x, params=params)
    # One-hot encode y if needed
    return jnp.mean((logits - y) ** 2)

# Create data loaders (generators that yield (x, y) batches)
def train_loader():
    for _ in range(100):
        yield (jnp.ones((32, 784)), jnp.zeros((32, 10)))

def val_loader():
    for _ in range(20):
        yield (jnp.ones((32, 784)), jnp.zeros((32, 10)))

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
    Mean(name="loss"),
]

# Create initial checkpoint
initial_checkpoint = Checkpoint(
    params=model.params,
    optimizer_state=optimizer.init(model.params),
)

# Train
result_checkpoint = trainer(
    model.forward,
    loss_fn,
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
    num_epochs=10,  # Train 7 more epochs
    checkpoint_dir="./checkpoints"
)

result_checkpoint = trainer(
    model.forward,
    loss_fn,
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
    model.forward,
    loss_fn,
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

## Contributing

Contributions are welcome! Please follow these guidelines:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes and add tests
4. Commit your changes (`git commit -m 'Add amazing feature'`)
5. Push to the branch (`git push origin feature/amazing-feature`)
6. Open a Pull Request

### Development Setup

```bash
# Install in editable mode with dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/

# Format code
black xhaiku/

# Run linter
flake8 xhaiku/
```

## Troubleshooting

### Common Issues

**Issue: "rng has to be jax.Array"**
- Ensure you're passing a JAX random key created with `jax.random.PRNGKey(seed)`

**Issue: Shape mismatch during initialization**
- Verify `input_shape` matches your model's expected input (excluding batch dimension)

**Issue: Checkpoint loading fails**
- Ensure the checkpoint file path is correct and the file exists
- Verify the file is a valid xhaiku checkpoint (created with `Checkpoint.save()`)

**Issue: Metrics not appearing in console output**
- Ensure metrics are passed as a list: `metrics=[Accuracy(), ...]`
- Verify your batch format matches expectations (dict with `x`/`y` keys or tuple `(x, y)`)
- Check that dataloaders yield batches in the expected format

**Issue: Training doesn't use GPU/TPU**
- JAX handles device placement automatically
- Verify JAX recognizes your device: `jax.devices()` or `jax.device_count()`
- Check environment variables: `XLA_FLAGS`, `CUDA_VISIBLE_DEVICES`, etc.

**Issue: Validation metrics are None**
- Provide both train and validation loaders: `dataloaders=[train_loader, val_loader]`
- Ensure validation loader is not empty and yields proper batches

**Issue: Memory usage is high during training**
- Reduce batch size in your dataloaders
- Reduce checkpoint saving frequency (`checkpoint_interval`)
- Use gradient checkpointing or model parallelism for large models

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use xhaiku in your research, please cite:

```bibtex
@software{xhaiku2026,
  title={xhaiku: Hassle-Free Machine Learning with Haiku},
  author={Sarkar, Kandarpa},
  year={2026},
  url={https://github.com/yourusername/xhaiku}
}
```

## Acknowledgments

- DeepMind's [Haiku](https://github.com/deepmind/dm-haiku) team for the excellent neural network library
- Google's [JAX](https://github.com/google/jax) team for the powerful array computation framework

---

**Made with ❤️ for the machine learning community**

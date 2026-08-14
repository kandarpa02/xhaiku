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
  - [Type System](#type-system)
- [Examples](#examples)
- [Contributing](#contributing)
- [License](#license)

## Features

- **Simplified Model Transformation**: Effortless conversion of Haiku modules to transformed functions with automatic parameter initialization
- **Checkpoint Management**: Built-in checkpoint saving and loading with support for optimizer and scheduler states
- **Type Safety**: Comprehensive type annotations using JAX and Haiku types
- **JAX Integration**: Full compatibility with JAX transformations (jit, vmap, grad)
- **Flexible Training State**: Support for custom optimizer states, learning rate schedulers, and application-specific metadata
- **Minimal Boilerplate**: Write neural network code without managing initialization and apply functions separately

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

### Basic Model Initialization

```python
import jax
import jax.numpy as jnp
import haiku as hk
from xhaiku import transform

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

# Use the model
x = jnp.ones((1, 784))
output = model.forward(x, params=model.params)
print(output.shape)  # (1, 10)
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

Utilities for managing training workflows:

- **Checkpoint**: Comprehensive checkpoint management with flexible state tracking
- **Trainer**: High-level training loop abstraction (in development)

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

A callable that accepts a Haiku module class and returns a `Bucket` instance.

**Raises:**

- `ValueError`: If `rng` is not a JAX array

**Example:**

```python
rng = jax.random.PRNGKey(0)
init = transform(rng, input_shape=(784,), dtype=jnp.float32)
model = init(MyModel)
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
| `extras` | `dict` | `{}` | Application-specific data |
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

### Type System

All type definitions are in `xhaiku.typing`:

```python
from xhaiku.typing import Transformed, haiku_model, rngtype, d_type, PyTree

# Type annotations for your code
def my_function(model: haiku_model, params: PyTree) -> PyTree:
    pass
```

## Examples

### Example 1: Simple MLP Training Setup

```python
import jax
import jax.numpy as jnp
import jax.experimental.key_reuse
import haiku as hk
import optax
from xhaiku import transform
from xhaiku.training_tools import Checkpoint

# Define model
class MLP(hk.Module):
    def __call__(self, x):
        for hidden_size in [256, 128]:
            x = hk.Linear(hidden_size)(x)
            x = jax.nn.relu(x)
        x = hk.Linear(10)(x)
        return x

# Initialize
rng = jax.random.PRNGKey(42)
init_fn = transform(rng, input_shape=(784,))
model = init_fn(MLP)

# Create optimizer
optimizer = optax.adam(learning_rate=1e-3)
opt_state = optimizer.init(model.params)

# Training step
def loss_fn(params, x, y):
    logits = model.forward(x, params=params)
    return jnp.mean((logits - y) ** 2)

@jax.jit
def train_step(params, opt_state, x, y):
    loss, grads = jax.value_and_grad(loss_fn)(params, x, y)
    updates, opt_state = optimizer.update(grads, opt_state)
    params = optax.apply_updates(params, updates)
    return params, opt_state, loss

# Training loop
x_batch = jnp.ones((32, 784))
y_batch = jnp.zeros((32, 10))

for step in range(100):
    model.params, opt_state, loss = train_step(model.params, opt_state, x_batch, y_batch)
    
    if step % 10 == 0:
        print(f"Step {step}: Loss = {loss:.4f}")

# Save checkpoint
checkpoint = Checkpoint(
    params=model.params,
    optimizer_state=opt_state,
    step=100,
    epoch=1
)
checkpoint.save("./checkpoints")
```

### Example 2: Loading and Resuming Training

```python
from pathlib import Path
from xhaiku.training_tools import Checkpoint

# Load checkpoint
checkpoint_path = Path("./checkpoints/epoch_0001.zip")
checkpoint = Checkpoint.load(checkpoint_path)

# Resume training
model.params = checkpoint.params
opt_state = checkpoint.optimizer_state
start_step = checkpoint.step
start_epoch = checkpoint.epoch

print(f"Resuming from step {start_step}, epoch {start_epoch}")

# Continue training...
for step in range(start_step, start_step + 100):
    model.params, opt_state, loss = train_step(
        model.params, opt_state, x_batch, y_batch
    )
```

### Example 3: Custom Metadata and Extras

```python
checkpoint = Checkpoint(
    params=model.params,
    optimizer_state=opt_state,
    step=500,
    epoch=5,
    extras={
        "learning_rate": 1e-3,
        "batch_size": 32,
        "data_augmentation": True
    },
    metadata={
        "model_version": "v2.0",
        "architecture": "MLP-256-128-10",
        "created_at": "2026-01-15T10:30:00Z",
        "dataset": "MNIST"
    }
)

path = checkpoint.save("./checkpoints")

# Load and access metadata
restored = Checkpoint.load(path)
print(f"Model version: {restored.metadata['model_version']}")
print(f"Learning rate: {restored.extras['learning_rate']}")
```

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

"""High-level training loop utilities for xhaiku models."""

from typing import Callable, Iterable, Optional, Dict, Any, List
from dataclasses import dataclass, field
from datetime import datetime
import time
import jax
import jax.numpy as jnp
from .checkpoint import Checkpoint
from .metrics import Metric


@dataclass
class TrainConfig:
    """Configuration for the training loop.
    
    Attributes:
        num_epochs: Number of training epochs.
        log_interval: Logging frequency (every N steps).
        checkpoint_interval: Checkpoint saving frequency (every N epochs).
        checkpoint_dir: Directory to save checkpoints.
    """
    num_epochs: int = 10
    log_interval: int = 10
    checkpoint_interval: int = 1
    checkpoint_dir: Optional[str] = None


def trainer(
    model_apply: Callable,
    loss_fn: Callable,
    optimizer,
    dataloaders: List[Iterable],
    checkpoint: Checkpoint,
    config: Optional[TrainConfig] = None,
    metrics: Optional[List[Metric]] = None,
) -> Checkpoint:
    """High-level training loop for xhaiku models.
    
    This is the primary trainer function designed to handle the complexity of training loops,
    allowing users to focus on model architecture and loss functions instead of boilerplate code.
    
    Args:
        model_apply: Model forward function (will be JIT compiled internally).
                     Should accept (x, params, rng_key=None) and return output.
        loss_fn: Loss function with signature (params, batch, model_apply) -> loss.
        optimizer: Optax optimizer instance with .init() and .update() methods.
        dataloaders: List of data loaders [train_loader, val_loader, ...].
                     Each loader should be a re-iterable source of batches.
        checkpoint: Checkpoint object containing initial params and optimizer state.
                    For fresh runs, create with initialized params and opt_state.
                    For resuming, load from disk with Checkpoint.load().
        config: Training configuration (TrainConfig instance).
        metrics: Optional list of Metric objects to track during training.
                 Each metric should have update() and result() methods.
        
    Returns:
        Checkpoint object containing:
            - params: Final model parameters
            - optimizer_state: Final optimizer state
            - step: Total training steps
            - epoch: Total epochs trained
            - metadata: Training metrics and timestamps
            - extras: Additional configuration and metadata
            
    Example:
        >>> from xhaiku.training_tools import Metric, Accuracy, Mean
        >>> config = TrainConfig(num_epochs=10, checkpoint_dir="./checkpoints")
        >>> initial_checkpoint = Checkpoint(params=model.params, optimizer_state=opt_state)
        >>> metrics = [Mean(name="loss"), Accuracy(name="accuracy")]
        >>> result_checkpoint = trainer(
        ...     model.forward,
        ...     loss_fn,
        ...     optimizer,
        ...     [train_loader, val_loader],
        ...     checkpoint=initial_checkpoint,
        ...     config=config,
        ...     metrics=metrics
        ... )
    """
    if config is None:
        config = TrainConfig()
    
    if not dataloaders:
        raise ValueError("At least one dataloader (train) must be provided.")
    
    if checkpoint is None:
        raise ValueError("checkpoint must be provided for trainer initialization.")
    
    if metrics is None:
        metrics = []
    
    train_loader = dataloaders[0]
    val_loader = dataloaders[1] if len(dataloaders) > 1 else None
    
    # JIT compile the model application and loss computation
    apply_fn_jitted = jax.jit(model_apply)
    
    def compute_loss(params, batch):
        """Compute loss for a batch."""
        return loss_fn(params, batch, apply_fn_jitted)
    
    # Extract state from checkpoint
    params = checkpoint.params
    opt_state = checkpoint.optimizer_state if checkpoint.optimizer_state is not None else optimizer.init(params)
    start_epoch = checkpoint.epoch
    global_step = checkpoint.step
    
    metrics_history = checkpoint.extras.get("metrics_history", []) if checkpoint.extras else []
    
    print("=" * 80)
    print(f"Training Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total Epochs: {config.num_epochs}")
    print(f"Resuming from Epoch: {start_epoch}, Step: {global_step}")
    if metrics:
        print(f"Tracking Metrics: {', '.join([m.name for m in metrics])}")
    print("=" * 80)
    
    for epoch in range(start_epoch, config.num_epochs):
        epoch_start = time.time()
        train_losses = []
        
        # Reset metrics for this epoch
        for metric in metrics:
            metric.reset_state()
        
        # Training phase
        for step, batch in enumerate(train_loader):
            # Compute loss and gradients
            loss, grads = jax.value_and_grad(compute_loss)(params, batch)
            train_losses.append(float(loss))
            
            # Update parameters
            updates, opt_state = optimizer.update(grads, opt_state, params)
            params = jax.tree_util.tree_map(
                lambda p, u: p + u, params, updates
            )
            
            # Update metrics if batch has predictions and targets
            # Assumes batch is a dict with 'x' and 'y' or tuple (x, y)
            if isinstance(batch, dict) and 'x' in batch and 'y' in batch:
                x, y = batch['x'], batch['y']
            elif isinstance(batch, (tuple, list)) and len(batch) >= 2:
                x, y = batch[0], batch[1]
            else:
                x, y = None, None
            
            if x is not None and y is not None:
                # Get predictions
                predictions = apply_fn_jitted(x, params=params)
                for metric in metrics:
                    metric.update(predictions, y)
            
            global_step += 1
            
            # Log training progress
            if (step + 1) % config.log_interval == 0:
                avg_loss = jnp.mean(jnp.array(train_losses[-config.log_interval:]))
                metric_str = ""
                if metrics:
                    metric_values = [f"{m.name}: {m.result():.6f}" for m in metrics]
                    metric_str = " | " + " | ".join(metric_values)
                print(
                    f"[Epoch {epoch + 1}/{config.num_epochs}] "
                    f"Step {step + 1} | "
                    f"Train Loss: {avg_loss:.6f}{metric_str}"
                )
        
        epoch_time = time.time() - epoch_start
        avg_train_loss = jnp.mean(jnp.array(train_losses))
        
        # Collect training metrics
        epoch_metrics = {
            "epoch": epoch + 1,
            "train_loss": float(avg_train_loss),
            "val_loss": None,
            "epoch_time": epoch_time,
            "global_step": global_step,
            "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        }
        
        # Add trained metrics to epoch metrics
        for metric in metrics:
            epoch_metrics[f"train_{metric.name}"] = metric.result()
        
        # Validation phase (if val_loader provided)
        val_loss = None
        if val_loader is not None:
            val_losses = []
            
            # Reset metrics for validation
            for metric in metrics:
                metric.reset_state()
            
            for batch in val_loader:
                loss = compute_loss(params, batch)
                val_losses.append(float(loss))
                
                # Update metrics if batch has predictions and targets
                if isinstance(batch, dict) and 'x' in batch and 'y' in batch:
                    x, y = batch['x'], batch['y']
                elif isinstance(batch, (tuple, list)) and len(batch) >= 2:
                    x, y = batch[0], batch[1]
                else:
                    x, y = None, None
                
                if x is not None and y is not None:
                    predictions = apply_fn_jitted(x, params=params)
                    for metric in metrics:
                        metric.update(predictions, y)
            
            val_loss = jnp.mean(jnp.array(val_losses))
            epoch_metrics["val_loss"] = float(val_loss)
            
            # Add validation metrics to epoch metrics
            for metric in metrics:
                epoch_metrics[f"val_{metric.name}"] = metric.result()
        
        metrics_history.append(epoch_metrics)
        
        # Print epoch summary
        val_str = f" | Val Loss: {val_loss:.6f}" if val_loss is not None else ""
        metric_str = ""
        if metrics:
            train_metric_values = [f"train_{m.name}: {epoch_metrics.get(f'train_{m.name}', 0):.6f}" for m in metrics]
            if val_loader is not None:
                val_metric_values = [f"val_{m.name}: {epoch_metrics.get(f'val_{m.name}', 0):.6f}" for m in metrics]
                metric_str = " | " + " | ".join(train_metric_values + val_metric_values)
            else:
                metric_str = " | " + " | ".join(train_metric_values)
        
        print(
            f"\n[Epoch {epoch + 1}/{config.num_epochs}] "
            f"Train Loss: {avg_train_loss:.6f}{val_str}{metric_str} | "
            f"Time: {epoch_time:.2f}s | "
            f"({datetime.now().strftime('%H:%M:%S')})"
        )
        
        # Checkpoint saving
        if config.checkpoint_dir is not None and (epoch + 1) % config.checkpoint_interval == 0:
            result_checkpoint = Checkpoint(
                params=params,
                optimizer_state=opt_state,
                step=global_step,
                epoch=epoch + 1,
                scheduler_state=checkpoint.scheduler_state,
                extras={
                    "config": {
                        "num_epochs": config.num_epochs,
                        "log_interval": config.log_interval,
                    },
                    "metrics_history": metrics_history,
                },
                metadata={
                    "timestamp": datetime.now().isoformat(),
                    "train_loss": float(avg_train_loss),
                    "val_loss": float(val_loss) if val_loss is not None else None,
                },
            )
            path = result_checkpoint.save(config.checkpoint_dir)
            print(f"✓ Checkpoint saved: {path}")
        
        print("-" * 80)
    
    print("=" * 80)
    print(f"Training Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total Steps: {global_step}")
    print("=" * 80)
    
    # Return final checkpoint
    final_checkpoint = Checkpoint(
        params=params,
        optimizer_state=opt_state,
        step=global_step,
        epoch=config.num_epochs,
        scheduler_state=checkpoint.scheduler_state,
        extras={
            "config": {
                "num_epochs": config.num_epochs,
                "log_interval": config.log_interval,
            },
            "metrics_history": metrics_history,
        },
        metadata={
            "timestamp": datetime.now().isoformat(),
            "training_completed": True,
        },
    )
    
    return final_checkpoint


def distributed_trainer(
    model_apply: Callable,
    loss_fn: Callable,
    optimizer,
    dataloaders: List[Iterable],
    checkpoint: Checkpoint,
    config: Optional[TrainConfig] = None,
    strategy: str = "data_parallel",
) -> Checkpoint:
    """Advanced trainer for distributed training strategies.
    
    This trainer handles complex distributed training scenarios including:
    - Data parallelism across multiple devices
    - Model parallelism
    - Pipeline parallelism
    - Mixed precision training
    
    Args:
        model_apply: Model forward function (will be JIT compiled internally).
        loss_fn: Loss function with signature (params, batch, model_apply) -> loss.
        optimizer: Optax optimizer instance.
        dataloaders: List of data loaders [train_loader, val_loader, ...].
        checkpoint: Checkpoint object containing initial params and optimizer state.
        config: Training configuration.
        strategy: Distribution strategy ('data_parallel', 'model_parallel', etc.).
        
    Returns:
        Checkpoint object containing final training state and metrics.
        
    Note:
        This is a placeholder for advanced distributed training strategies.
        Full implementation with pmap/shard support coming soon.
    """
    # TODO: Implement distributed training with:
    # - jax.pmap for data parallelism
    # - jax.experimental.mesh_utils for complex strategies
    # - Gradient accumulation
    # - Synchronization across devices
    # - Loss scaling for mixed precision
    
    raise NotImplementedError(
        "distributed_trainer is not yet implemented. "
        "Use the standard 'trainer' function for now. "
        "Advanced distributed strategies coming in a future release."
    )

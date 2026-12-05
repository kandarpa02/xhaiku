"""High-level training loop utilities for xhaiku models."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
import inspect
import time
from typing import Any

import jax

from .checkpoint import Checkpoint
from .metrics import Metric


@dataclass
class TrainConfig:
    """Configuration for a training run."""

    num_epochs: int = 10
    log_interval: int = 10
    checkpoint_interval: int = 1
    checkpoint_dir: str | None = None


def _split_loss_output(output: Any) -> tuple[Any, Any]:
    """Separate a scalar loss from optional auxiliary predictions."""
    if isinstance(output, Mapping):
        if "loss" not in output:
            raise ValueError("A loss dictionary must contain a 'loss' entry.")
        return output["loss"], output.get("predictions")
    if isinstance(output, (tuple, list)) and len(output) == 2:
        loss, auxiliary = output
        if isinstance(auxiliary, Mapping):
            return loss, auxiliary.get("predictions")
        return loss, auxiliary
    return output, None


def _batch_targets(batch: Any) -> Any:
    if isinstance(batch, Mapping):
        return batch.get("y")
    if isinstance(batch, (tuple, list)) and len(batch) >= 2:
        return batch[1]
    return None


def _update_metrics(
    metrics: list[Metric],
    predictions: Any,
    batch: Any,
) -> None:
    if not metrics:
        return
    targets = _batch_targets(batch)
    if predictions is None or targets is None:
        raise ValueError(
            "Metrics require loss_fn to return predictions as auxiliary output. "
            "Return (loss, {'predictions': predictions}) or "
            "(loss, predictions) from loss_fn."
        )
    for metric in metrics:
        metric.update(predictions, targets)


def _check_batch_count(loader: Iterable, name: str) -> None:
    try:
        if len(loader) == 0:
            raise ValueError(f"The {name} loader must contain at least one batch.")
    except TypeError:
        # Generic iterables do not have to expose their length. The epoch
        # summary below still reports an empty epoch instead of NaN.
        pass


def _mean(values: list[float]) -> float:
    if not values:
        raise ValueError("A dataloader yielded no batches for an epoch.")
    return sum(values) / len(values)


def trainer(
    loss_fn: Callable,
    optimizer,
    dataloaders: list[Iterable],
    checkpoint: Checkpoint,
    config: TrainConfig | None = None,
    metrics: list[Metric] | None = None,
    static_argnames: str | Iterable[str] | None = ("is_training",),
    static_kwargs: Mapping[str, Any] | None = None,
) -> Checkpoint:
    """Train a model with one compiled train step and one compiled eval step.

    ``loss_fn`` owns the model invocation and must accept ``(params, batch)``.
    It may additionally accept keyword-only static configuration. The default
    ``static_argnames=('is_training',)`` supplies ``True`` for training and
    ``False`` for evaluation, which allows Python branching on training mode.

    A loss may return a scalar, ``(loss, predictions)``, or
    ``(loss, {'predictions': predictions})``. Auxiliary predictions are used by
    metrics without running a second forward pass.
    """
    if config is None:
        config = TrainConfig()
    if not dataloaders:
        raise ValueError("At least one dataloader (train) must be provided.")
    if checkpoint is None:
        raise ValueError("checkpoint must be provided for trainer initialization.")
    if not callable(loss_fn):
        raise TypeError("loss_fn must be callable.")
    if not hasattr(optimizer, "init") or not hasattr(optimizer, "update"):
        raise TypeError("optimizer must provide init(params) and update(...).")
    if config.num_epochs < 0:
        raise ValueError("num_epochs must be non-negative.")
    if config.log_interval <= 0 or config.checkpoint_interval <= 0:
        raise ValueError("log_interval and checkpoint_interval must be positive.")
    if isinstance(static_argnames, str):
        static_names = (static_argnames,)
    else:
        try:
            static_names = tuple(static_argnames) if static_argnames is not None else ()
        except TypeError as error:
            raise TypeError("static_argnames must be a string or iterable of strings.") from error
    if not all(isinstance(name, str) and name for name in static_names):
        raise TypeError("static_argnames must contain nonempty strings.")
    if len(set(static_names)) != len(static_names):
        raise ValueError("static_argnames must not contain duplicates.")
    if "params" in static_names or "batch" in static_names:
        raise ValueError("params and batch must remain traced JAX arguments.")
    static_values = dict(static_kwargs or {})
    unknown_static = set(static_values) - set(static_names)
    if unknown_static:
        raise ValueError(
            f"static_kwargs contains arguments absent from static_argnames: "
            f"{sorted(unknown_static)!r}."
        )
    if "is_training" in static_values:
        raise ValueError("is_training is managed by the trainer and cannot be overridden.")

    try:
        signature = inspect.signature(loss_fn)
    except (TypeError, ValueError):
        signature = None
    if signature is not None:
        parameters = signature.parameters
        missing = set(static_names) - set(parameters)
        has_var_keyword = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        if missing and not has_var_keyword:
            raise ValueError(
                f"loss_fn does not accept static arguments {sorted(missing)!r}."
            )
        for name in static_names:
            parameter = parameters.get(name)
            if parameter is not None and parameter.kind not in (
                inspect.Parameter.KEYWORD_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            ):
                raise ValueError(f"Static loss argument {name!r} must be a named parameter.")

    def compute_loss(params, batch, **kwargs):
        return _split_loss_output(loss_fn(params, batch, **kwargs))

    def train_step(params, opt_state, batch, **kwargs):
        (loss, predictions), gradients = jax.value_and_grad(
            compute_loss,
            has_aux=True,
        )(params, batch, **kwargs)
        updates, opt_state = optimizer.update(gradients, opt_state, params)
        params = jax.tree_util.tree_map(lambda p, u: p + u, params, updates)
        return params, opt_state, loss, predictions

    def eval_step(params, batch, **kwargs):
        return compute_loss(params, batch, **kwargs)

    train_step = jax.jit(train_step, static_argnames=static_names)
    eval_step = jax.jit(eval_step, static_argnames=static_names)

    params = checkpoint.params
    opt_state = (
        checkpoint.optimizer_state
        if checkpoint.optimizer_state is not None
        else optimizer.init(params)
    )
    global_step = checkpoint.step
    metrics_history = (
        checkpoint.extras.get("metrics_history", []) if checkpoint.extras else []
    )
    metrics = list(metrics or [])
    train_loader = dataloaders[0]
    val_loader = dataloaders[1] if len(dataloaders) > 1 else None
    _check_batch_count(train_loader, "training")
    if val_loader is not None:
        _check_batch_count(val_loader, "validation")

    print("=" * 80)
    print(f"Training Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total Epochs: {config.num_epochs}")
    print(f"Resuming from Epoch: {checkpoint.epoch}, Step: {global_step}")
    if metrics:
        print(f"Tracking Metrics: {', '.join(metric.name for metric in metrics)}")
    print("=" * 80)

    for epoch in range(checkpoint.epoch, config.num_epochs):
        epoch_start = time.time()
        train_losses: list[float] = []
        for metric in metrics:
            metric.reset_state()

        train_static = {
            **static_values,
            **({"is_training": True} if "is_training" in static_names else {}),
        }
        for step, batch in enumerate(train_loader):
            params, opt_state, loss, predictions = train_step(
                params,
                opt_state,
                batch,
                **train_static,
            )
            train_losses.append(float(loss))
            _update_metrics(metrics, predictions, batch)
            global_step += 1

            if (step + 1) % config.log_interval == 0:
                average_loss = sum(
                    train_losses[-config.log_interval :]
                ) / len(train_losses[-config.log_interval :])
                metric_str = ""
                if metrics:
                    metric_str = " | " + " | ".join(
                        f"{metric.name}: {metric.result():.6f}"
                        for metric in metrics
                    )
                print(
                    f"[Epoch {epoch + 1}/{config.num_epochs}] "
                    f"Step {step + 1} | Train Loss: {average_loss:.6f}{metric_str}"
                )

        average_train_loss = _mean(train_losses)
        epoch_metrics = {
            "epoch": epoch + 1,
            "train_loss": average_train_loss,
            "val_loss": None,
            "epoch_time": time.time() - epoch_start,
            "global_step": global_step,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        for metric in metrics:
            epoch_metrics[f"train_{metric.name}"] = metric.result()

        val_loss = None
        if val_loader is not None:
            val_losses: list[float] = []
            for metric in metrics:
                metric.reset_state()
            eval_static = {
                **static_values,
                **({"is_training": False} if "is_training" in static_names else {}),
            }
            for batch in val_loader:
                loss, predictions = eval_step(params, batch, **eval_static)
                val_losses.append(float(loss))
                _update_metrics(metrics, predictions, batch)
            val_loss = _mean(val_losses)
            epoch_metrics["val_loss"] = val_loss
            for metric in metrics:
                epoch_metrics[f"val_{metric.name}"] = metric.result()

        epoch_metrics["epoch_time"] = time.time() - epoch_start
        metrics_history.append(epoch_metrics)
        val_str = f" | Val Loss: {val_loss:.6f}" if val_loss is not None else ""
        metric_str = ""
        if metrics:
            metric_values = [
                f"train_{metric.name}: {epoch_metrics.get(f'train_{metric.name}', 0):.6f}"
                for metric in metrics
            ]
            if val_loader is not None:
                metric_values.extend(
                    f"val_{metric.name}: {epoch_metrics.get(f'val_{metric.name}', 0):.6f}"
                    for metric in metrics
                )
            metric_str = " | " + " | ".join(metric_values)
        print(
            f"\n[Epoch {epoch + 1}/{config.num_epochs}] "
            f"Train Loss: {average_train_loss:.6f}{val_str}{metric_str} | "
            f"Time: {epoch_metrics['epoch_time']:.2f}s | "
            f"({datetime.now().strftime('%H:%M:%S')})"
        )

        if (
            config.checkpoint_dir is not None
            and (epoch + 1) % config.checkpoint_interval == 0
        ):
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
                    "train_loss": average_train_loss,
                    "val_loss": val_loss,
                },
            )
            path = result_checkpoint.save(config.checkpoint_dir)
            print(f"✓ Checkpoint saved: {path}")
        print("-" * 80)

    print("=" * 80)
    print(f"Training Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total Steps: {global_step}")
    print("=" * 80)
    return Checkpoint(
        params=params,
        optimizer_state=opt_state,
        scheduler_state=checkpoint.scheduler_state,
        step=global_step,
        epoch=config.num_epochs,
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


def distributed_trainer(
    loss_fn: Callable,
    optimizer,
    dataloaders: list[Iterable],
    checkpoint: Checkpoint,
    config: TrainConfig | None = None,
    strategy: str = "data_parallel",
) -> Checkpoint:
    """Placeholder for distributed training strategies."""
    raise NotImplementedError(
        "distributed_trainer is not yet implemented. "
        "Use the standard 'trainer' function for now. "
        "Advanced distributed strategies coming in a future release."
    )

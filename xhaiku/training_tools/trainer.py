"""High-level training loop utilities for xhaiku models."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
import inspect
import time
from typing import Any

import jax
from tqdm.auto import tqdm

from .checkpoint import Checkpoint
from .metrics import Metric


@dataclass
class TrainConfig:
    """Configuration for a training run."""

    num_epochs: int = 10
    log_interval: int | None = None
    checkpoint_dir: str | None = None
    show_progress: bool = True
    save_strategy: dict[str, int] | None = None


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
            "Metrics require train_fn or val_fn to return predictions as "
            "auxiliary output. Return (loss, {'predictions': predictions}) or "
            "(loss, predictions)."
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


def _normalize_save_strategy(
    strategy: Mapping[str, int] | None,
) -> tuple[int | None, int | None]:
    """Return independent epoch and global-step save intervals."""
    if strategy is None:
        strategy = {"epoch": 1}
    if not isinstance(strategy, Mapping):
        raise TypeError("save_strategy must be a mapping with 'epoch' and/or 'step'.")
    unknown = set(strategy) - {"epoch", "step"}
    if unknown:
        raise ValueError(f"Unknown save_strategy keys: {sorted(unknown)!r}.")
    intervals = {}
    for name in ("epoch", "step"):
        value = strategy.get(name)
        if value is None:
            intervals[name] = None
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"save_strategy[{name!r}] must be a positive integer.")
        intervals[name] = value
    return intervals["epoch"], intervals["step"]


def _mean(values: list[float]) -> float:
    if not values:
        raise ValueError("A dataloader yielded no batches for an epoch.")
    return sum(values) / len(values)


def _normalize_static_config(
    function_spec: Callable | Mapping[Callable, str | Iterable[str]],
    kwargs: Mapping[str, Any] | None,
    *,
    function_name: str,
    mode: str,
) -> tuple[Callable, tuple[str, ...], dict[str, Any]]:
    """Resolve a callable and its function-local static JIT configuration."""
    if isinstance(function_spec, Mapping):
        if len(function_spec) != 1:
            raise ValueError(
                f"{function_name} mapping must contain exactly one callable."
            )
        function, argnames = next(iter(function_spec.items()))
    else:
        function, argnames = function_spec, ()
    if not callable(function):
        raise TypeError(f"{function_name} must be callable.")

    if isinstance(argnames, str):
        names = (argnames,)
    else:
        try:
            names = tuple(argnames) if argnames is not None else ()
        except TypeError as error:
            raise TypeError(
                f"{function_name} static names must be a string or iterable "
                "of strings."
            ) from error
    if not all(isinstance(name, str) and name for name in names):
        raise TypeError(f"{function_name} static names must be nonempty strings.")
    if len(set(names)) != len(names):
        raise ValueError(f"{function_name} static names must not contain duplicates.")
    if "params" in names or "batch" in names:
        raise ValueError("params and batch must remain traced JAX arguments.")

    values = dict(kwargs or {})
    unknown = set(values) - set(names)
    if unknown:
        raise ValueError(
            f"{function_name}_static_kwargs contains arguments absent from its "
            f"static configuration: {sorted(unknown)!r}."
        )
    if "is_training" in values:
        raise ValueError(
            "is_training is managed by the trainer and cannot be overridden."
        )

    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        signature = None
    if signature is not None:
        parameters = signature.parameters
        missing = set(names) - set(parameters)
        has_var_keyword = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        if missing and not has_var_keyword:
            raise ValueError(
                f"{function_name} does not accept static arguments "
                f"{sorted(missing)!r}."
            )
        for name in names:
            parameter = parameters.get(name)
            if parameter is not None and parameter.kind not in (
                inspect.Parameter.KEYWORD_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            ):
                raise ValueError(
                    f"Static {mode} argument {name!r} must be a named parameter."
                )
    return function, names, values


def trainer(
    train_fn: Callable | Mapping[Callable, str | Iterable[str]],
    optimizer,
    dataloaders: list[Iterable],
    checkpoint: Checkpoint,
    config: TrainConfig | None = None,
    metrics: list[Metric] | None = None,
    val_fn: Callable | Mapping[Callable, str | Iterable[str]] | None = None,
    train_static_kwargs: Mapping[str, Any] | None = None,
    val_static_kwargs: Mapping[str, Any] | None = None,
) -> Checkpoint:
    """Train with separate compiled training and validation functions.

    ``train_fn`` owns the training model invocation and accepts
    ``(params, batch)``. ``val_fn`` optionally owns the validation invocation;
    when omitted, ``train_fn`` is reused for validation. Each function may
    return a scalar loss, ``(loss, predictions)``, or
    ``(loss, {'predictions': predictions})``.

    Each function may be passed directly for no static arguments, or as a
    single-entry mapping ``{function: static_names}``. When ``val_fn`` is
    omitted, the training callable and static configuration are inherited. A
    separate validation function has no static arguments by default. If
    ``is_training`` is configured, the trainer supplies ``True`` for training
    and ``False`` for validation automatically.
    """
    if config is None:
        config = TrainConfig()
    if not dataloaders:
        raise ValueError("At least one dataloader (train) must be provided.")
    if checkpoint is None:
        raise ValueError("checkpoint must be provided for trainer initialization.")
    if not hasattr(optimizer, "init") or not hasattr(optimizer, "update"):
        raise TypeError("optimizer must provide init(params) and update(...).")
    if config.num_epochs < 0:
        raise ValueError("num_epochs must be non-negative.")
    if config.log_interval is not None and config.log_interval <= 0:
        raise ValueError("log_interval must be None or a positive integer.")
    epoch_interval, step_interval = _normalize_save_strategy(config.save_strategy)
    normalized_strategy = {
        name: interval
        for name, interval in (("epoch", epoch_interval), ("step", step_interval))
        if interval is not None
    }
    if not isinstance(config.show_progress, bool):
        raise TypeError("show_progress must be a boolean.")

    # Reusing train_fn also inherits its static configuration. A distinct
    # validation function defaults to no static names, avoiding train-only
    # options leaking into evaluation.
    validation_spec = train_fn if val_fn is None else val_fn
    if val_fn is None and val_static_kwargs is None:
        val_static_kwargs = train_static_kwargs

    train_fn, train_names, train_values = _normalize_static_config(
        train_fn,
        train_static_kwargs,
        function_name="train_fn",
        mode="training",
    )
    validation_fn, val_names, val_values = _normalize_static_config(
        validation_spec,
        val_static_kwargs,
        function_name="val_fn",
        mode="validation",
    )

    def compute_train_loss(params, batch, **kwargs):
        return _split_loss_output(train_fn(params, batch, **kwargs))

    def compute_val_loss(params, batch, **kwargs):
        return _split_loss_output(validation_fn(params, batch, **kwargs))

    def train_step(params, opt_state, batch, **kwargs):
        (loss, predictions), gradients = jax.value_and_grad(
            compute_train_loss,
            has_aux=True,
        )(params, batch, **kwargs)
        updates, opt_state = optimizer.update(gradients, opt_state, params)
        params = jax.tree_util.tree_map(lambda p, u: p + u, params, updates)
        return params, opt_state, loss, predictions

    def eval_step(params, batch, **kwargs):
        return compute_val_loss(params, batch, **kwargs)

    train_step = jax.jit(train_step, static_argnames=train_names)
    eval_step = jax.jit(eval_step, static_argnames=val_names)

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

    last_saved_step: int | None = None

    def save_checkpoint(
        epoch_number: int,
        train_loss: float | None = None,
        val_loss: float | None = None,
    ) -> None:
        if config.checkpoint_dir is None:
            return
        result_checkpoint = Checkpoint(
            params=params,
            optimizer_state=opt_state,
            step=global_step,
            epoch=epoch_number,
            scheduler_state=checkpoint.scheduler_state,
            extras={
                "config": {
                    "num_epochs": config.num_epochs,
                    "log_interval": config.log_interval,
                    "save_strategy": normalized_strategy,
                },
                "metrics_history": metrics_history,
            },
            metadata={
                "timestamp": datetime.now().isoformat(),
                "train_loss": train_loss,
                "val_loss": val_loss,
            },
        )
        path = result_checkpoint.save(config.checkpoint_dir, prefix="step")
        print(f"✓ Checkpoint saved: {path}")
        nonlocal last_saved_step
        last_saved_step = global_step

    for epoch in range(checkpoint.epoch, config.num_epochs):
        epoch_start = time.time()
        train_losses: list[float] = []
        for metric in metrics:
            metric.reset_state()

        train_static = {
            **train_values,
            **({"is_training": True} if "is_training" in train_names else {}),
        }
        progress = None
        if config.show_progress:
            try:
                total = len(train_loader)
            except TypeError:
                total = None
            progress = tqdm(
                total=total,
                desc=f"Epoch {epoch + 1}/{config.num_epochs}",
                unit="batch",
                leave=False,
            )
        try:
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
                if (
                    step_interval is not None
                    and global_step % step_interval == 0
                    and global_step != last_saved_step
                ):
                    save_checkpoint(epoch, train_loss=train_losses[-1])

                if config.log_interval is not None and (
                    step + 1
                ) % config.log_interval == 0:
                    recent_losses = train_losses[-config.log_interval :]
                    average_loss = sum(recent_losses) / len(recent_losses)
                    metric_str = ""
                    if metrics:
                        metric_str = " | " + " | ".join(
                            f"{metric.name}: {metric.result():.6f}"
                            for metric in metrics
                        )
                    message = (
                        f"[Epoch {epoch + 1}/{config.num_epochs}] "
                        f"Step {step + 1} | Train Loss: "
                        f"{average_loss:.6f}{metric_str}"
                    )
                    if progress is not None:
                        progress.write(message)
                    else:
                        print(message)
                if progress is not None:
                    postfix = {"loss": f"{train_losses[-1]:.4f}"}
                    if metrics:
                        postfix.update(
                            {
                                metric.name: f"{metric.result():.4f}"
                                for metric in metrics
                            }
                        )
                    progress.set_postfix(postfix, refresh=False)
                    progress.update()
        finally:
            if progress is not None:
                progress.close()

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
                **val_values,
                **({"is_training": False} if "is_training" in val_names else {}),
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

        if epoch_interval is not None and (epoch + 1) % epoch_interval == 0:
            # An epoch-boundary save includes validation results. If a step
            # trigger already fired at this global step, writing the same path
            # once with richer epoch metadata is preferable to a duplicate log.
            save_checkpoint(
                epoch + 1,
                train_loss=average_train_loss,
                val_loss=val_loss,
            )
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
                "save_strategy": normalized_strategy,
            },
            "metrics_history": metrics_history,
        },
        metadata={
            "timestamp": datetime.now().isoformat(),
            "training_completed": True,
        },
    )


def distributed_trainer(
    train_fn: Callable,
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

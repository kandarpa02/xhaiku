"""Metric classes for tracking and computing training metrics."""

from abc import ABC, abstractmethod
from typing import Optional, Union
import jax.numpy as jnp
import numpy as np


class Metric(ABC):
    """Base class for all metrics.
    
    A metric computes a quantity of interest during training and evaluation.
    Metrics maintain internal state that is updated via the update() method,
    and the current metric value is retrieved via the result() method.
    
    Example:
        >>> metric = Accuracy()
        >>> metric.update(predictions, targets)
        >>> current_value = metric.result()
        >>> metric.reset_state()
    """
    
    def __init__(self, name: str = "metric"):
        """Initialize the metric.
        
        Args:
            name: Name of the metric (used for logging).
        """
        self.name = name
    
    @abstractmethod
    def update(self, *args, **kwargs) -> None:
        """Update the metric with new data.
        
        Args:
            *args: Positional arguments (usually predictions and targets).
            **kwargs: Keyword arguments.
        """
        pass
    
    @abstractmethod
    def result(self) -> Union[float, jnp.ndarray]:
        """Compute and return the current metric value.
        
        Returns:
            Current metric value (scalar).
        """
        pass
    
    @abstractmethod
    def reset_state(self) -> None:
        """Reset the metric state."""
        pass
    
    def __call__(self, *args, **kwargs) -> Union[float, jnp.ndarray]:
        """Convenience method to compute metric directly.
        
        Typical usage:
            value = metric(predictions, targets)
        """
        self.reset_state()
        self.update(*args, **kwargs)
        return self.result()


class Mean(Metric):
    """Computes the mean of a given values.
    
    Example:
        >>> metric = Mean(name="loss")
        >>> metric.update(loss1)
        >>> metric.update(loss2)
        >>> mean_value = metric.result()  # (loss1 + loss2) / 2
    """
    
    def __init__(self, name: str = "mean"):
        super().__init__(name)
        self.total = 0.0
        self.count = 0
    
    def update(self, values: Union[float, jnp.ndarray, np.ndarray]) -> None:
        """Update metric with new values.
        
        Args:
            values: Scalar or array of values to add to running mean.
        """
        values = jnp.asarray(values)
        if values.ndim == 0:
            # Scalar
            self.total += float(values)
            self.count += 1
        else:
            # Array
            self.total += float(jnp.sum(values))
            self.count += values.size
    
    def result(self) -> float:
        """Return the current mean."""
        if self.count == 0:
            return 0.0
        return float(self.total / self.count)
    
    def reset_state(self) -> None:
        """Reset the metric state."""
        self.total = 0.0
        self.count = 0


class Accuracy(Metric):
    """Computes the accuracy of predictions.
    
    Accuracy is the fraction of predictions that match the targets.
    
    Example:
        >>> metric = Accuracy()
        >>> predictions = jnp.array([0, 1, 1, 0])
        >>> targets = jnp.array([0, 1, 0, 0])
        >>> metric.update(predictions, targets)
        >>> accuracy = metric.result()  # 0.75
    """
    
    def __init__(self, name: str = "accuracy"):
        super().__init__(name)
        self.correct = 0
        self.total = 0
    
    def update(
        self,
        y_pred: jnp.ndarray,
        y_true: jnp.ndarray,
    ) -> None:
        """Update accuracy metric.
        
        Args:
            y_pred: Predicted class indices (shape: (batch_size,) or (batch_size, num_classes))
            y_true: True class indices (shape: (batch_size,))
        """
        y_pred = jnp.asarray(y_pred)
        y_true = jnp.asarray(y_true)
        
        # If predictions are logits/probabilities, take argmax
        if y_pred.ndim > 1:
            y_pred = jnp.argmax(y_pred, axis=-1)
        
        matches = jnp.equal(y_pred, y_true)
        self.correct += int(jnp.sum(matches))
        self.total += len(y_true)
    
    def result(self) -> float:
        """Return the current accuracy."""
        if self.total == 0:
            return 0.0
        return float(self.correct / self.total)
    
    def reset_state(self) -> None:
        """Reset the metric state."""
        self.correct = 0
        self.total = 0


class TopKAccuracy(Metric):
    """Computes how often integer targets are in the top K predictions.
    
    Example:
        >>> metric = TopKAccuracy(k=5, name="top_5_accuracy")
        >>> logits = jnp.ones((10, 1000))  # 10 samples, 1000 classes
        >>> targets = jnp.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        >>> metric.update(logits, targets)
        >>> top_5_acc = metric.result()
    """
    
    def __init__(self, k: int = 5, name: str = "top_k_accuracy"):
        super().__init__(name)
        self.k = k
        self.correct = 0
        self.total = 0
    
    def update(
        self,
        y_pred: jnp.ndarray,
        y_true: jnp.ndarray,
    ) -> None:
        """Update top-k accuracy metric.
        
        Args:
            y_pred: Predicted logits or probabilities (shape: (batch_size, num_classes))
            y_true: True class indices (shape: (batch_size,))
        """
        y_pred = jnp.asarray(y_pred)
        y_true = jnp.asarray(y_true)
        
        # Get top-k indices
        top_k_indices = jnp.argsort(-y_pred, axis=-1)[:, :self.k]
        
        # Check if true label is in top-k
        matches = jnp.any(
            jnp.equal(top_k_indices, y_true[:, jnp.newaxis]),
            axis=1
        )
        self.correct += int(jnp.sum(matches))
        self.total += len(y_true)
    
    def result(self) -> float:
        """Return the current top-k accuracy."""
        if self.total == 0:
            return 0.0
        return float(self.correct / self.total)
    
    def reset_state(self) -> None:
        """Reset the metric state."""
        self.correct = 0
        self.total = 0


class BinaryAccuracy(Metric):
    """Computes the binary accuracy of predictions.
    
    For binary classification with sigmoid activation.
    
    Example:
        >>> metric = BinaryAccuracy()
        >>> predictions = jnp.array([0.9, 0.1, 0.8, 0.2])
        >>> targets = jnp.array([1.0, 0.0, 1.0, 0.0])
        >>> metric.update(predictions, targets)
        >>> accuracy = metric.result()  # 1.0
    """
    
    def __init__(self, threshold: float = 0.5, name: str = "binary_accuracy"):
        super().__init__(name)
        self.threshold = threshold
        self.correct = 0
        self.total = 0
    
    def update(
        self,
        y_pred: jnp.ndarray,
        y_true: jnp.ndarray,
    ) -> None:
        """Update binary accuracy metric.
        
        Args:
            y_pred: Predicted probabilities (shape: (batch_size,) or (batch_size, 1))
            y_true: True binary labels (shape: (batch_size,) or (batch_size, 1))
        """
        y_pred = jnp.asarray(y_pred).flatten()
        y_true = jnp.asarray(y_true).flatten()
        
        # Threshold predictions
        y_pred_binary = jnp.where(y_pred >= self.threshold, 1.0, 0.0)
        
        matches = jnp.equal(y_pred_binary, y_true)
        self.correct += int(jnp.sum(matches))
        self.total += len(y_true)
    
    def result(self) -> float:
        """Return the current binary accuracy."""
        if self.total == 0:
            return 0.0
        return float(self.correct / self.total)
    
    def reset_state(self) -> None:
        """Reset the metric state."""
        self.correct = 0
        self.total = 0


class CategoricalAccuracy(Metric):
    """Computes the categorical accuracy for multi-class classification.
    
    Alias for Accuracy for clarity with categorical targets.
    
    Example:
        >>> metric = CategoricalAccuracy()
        >>> logits = jnp.array([[0.1, 0.9], [0.8, 0.2], [0.3, 0.7]])
        >>> targets = jnp.array([1, 0, 1])
        >>> metric.update(logits, targets)
        >>> accuracy = metric.result()  # 1.0
    """
    
    def __init__(self, name: str = "categorical_accuracy"):
        super().__init__(name)
        self._accuracy_metric = Accuracy(name=name)
    
    def update(self, y_pred: jnp.ndarray, y_true: jnp.ndarray) -> None:
        """Update categorical accuracy metric."""
        self._accuracy_metric.update(y_pred, y_true)
    
    def result(self) -> float:
        """Return the current categorical accuracy."""
        return self._accuracy_metric.result()
    
    def reset_state(self) -> None:
        """Reset the metric state."""
        self._accuracy_metric.reset_state()


class MeanSquaredError(Metric):
    """Computes the mean squared error between predictions and targets.
    
    Example:
        >>> metric = MeanSquaredError()
        >>> predictions = jnp.array([1.0, 2.0, 3.0])
        >>> targets = jnp.array([1.1, 2.1, 2.9])
        >>> metric.update(predictions, targets)
        >>> mse = metric.result()
    """
    
    def __init__(self, name: str = "mse"):
        super().__init__(name)
        self.sum_squared_error = 0.0
        self.count = 0
    
    def update(
        self,
        y_pred: jnp.ndarray,
        y_true: jnp.ndarray,
    ) -> None:
        """Update MSE metric.
        
        Args:
            y_pred: Predicted values.
            y_true: True values.
        """
        y_pred = jnp.asarray(y_pred)
        y_true = jnp.asarray(y_true)
        
        squared_error = jnp.sum((y_pred - y_true) ** 2)
        self.sum_squared_error += float(squared_error)
        self.count += y_pred.size
    
    def result(self) -> float:
        """Return the current MSE."""
        if self.count == 0:
            return 0.0
        return float(self.sum_squared_error / self.count)
    
    def reset_state(self) -> None:
        """Reset the metric state."""
        self.sum_squared_error = 0.0
        self.count = 0


class MeanAbsoluteError(Metric):
    """Computes the mean absolute error between predictions and targets.
    
    Example:
        >>> metric = MeanAbsoluteError()
        >>> predictions = jnp.array([1.0, 2.0, 3.0])
        >>> targets = jnp.array([1.1, 2.1, 2.9])
        >>> metric.update(predictions, targets)
        >>> mae = metric.result()
    """
    
    def __init__(self, name: str = "mae"):
        super().__init__(name)
        self.sum_absolute_error = 0.0
        self.count = 0
    
    def update(
        self,
        y_pred: jnp.ndarray,
        y_true: jnp.ndarray,
    ) -> None:
        """Update MAE metric.
        
        Args:
            y_pred: Predicted values.
            y_true: True values.
        """
        y_pred = jnp.asarray(y_pred)
        y_true = jnp.asarray(y_true)
        
        absolute_error = jnp.sum(jnp.abs(y_pred - y_true))
        self.sum_absolute_error += float(absolute_error)
        self.count += y_pred.size
    
    def result(self) -> float:
        """Return the current MAE."""
        if self.count == 0:
            return 0.0
        return float(self.sum_absolute_error / self.count)
    
    def reset_state(self) -> None:
        """Reset the metric state."""
        self.sum_absolute_error = 0.0
        self.count = 0


class Precision(Metric):
    """Computes the precision of predictions.
    
    Precision = TP / (TP + FP)
    
    For binary classification.
    
    Example:
        >>> metric = Precision()
        >>> predictions = jnp.array([1, 1, 0, 1, 0])
        >>> targets = jnp.array([1, 0, 0, 1, 0])
        >>> metric.update(predictions, targets)
        >>> precision = metric.result()  # 2/3
    """
    
    def __init__(self, threshold: float = 0.5, name: str = "precision"):
        super().__init__(name)
        self.threshold = threshold
        self.tp = 0  # True positives
        self.fp = 0  # False positives
    
    def update(
        self,
        y_pred: jnp.ndarray,
        y_true: jnp.ndarray,
    ) -> None:
        """Update precision metric.
        
        Args:
            y_pred: Predicted probabilities or binary labels.
            y_true: True binary labels.
        """
        y_pred = jnp.asarray(y_pred).flatten()
        y_true = jnp.asarray(y_true).flatten()
        
        # Threshold if needed
        if jnp.max(y_pred) > 1.0 or jnp.min(y_pred) < 0.0:
            y_pred_binary = jnp.where(y_pred >= self.threshold, 1, 0)
        else:
            y_pred_binary = y_pred.astype(jnp.int32)
        
        self.tp += int(jnp.sum((y_pred_binary == 1) & (y_true == 1)))
        self.fp += int(jnp.sum((y_pred_binary == 1) & (y_true == 0)))
    
    def result(self) -> float:
        """Return the current precision."""
        if self.tp + self.fp == 0:
            return 0.0
        return float(self.tp / (self.tp + self.fp))
    
    def reset_state(self) -> None:
        """Reset the metric state."""
        self.tp = 0
        self.fp = 0


class Recall(Metric):
    """Computes the recall of predictions.
    
    Recall = TP / (TP + FN)
    
    For binary classification.
    
    Example:
        >>> metric = Recall()
        >>> predictions = jnp.array([1, 1, 0, 1, 0])
        >>> targets = jnp.array([1, 0, 0, 1, 0])
        >>> metric.update(predictions, targets)
        >>> recall = metric.result()  # 2/2
    """
    
    def __init__(self, threshold: float = 0.5, name: str = "recall"):
        super().__init__(name)
        self.threshold = threshold
        self.tp = 0  # True positives
        self.fn = 0  # False negatives
    
    def update(
        self,
        y_pred: jnp.ndarray,
        y_true: jnp.ndarray,
    ) -> None:
        """Update recall metric.
        
        Args:
            y_pred: Predicted probabilities or binary labels.
            y_true: True binary labels.
        """
        y_pred = jnp.asarray(y_pred).flatten()
        y_true = jnp.asarray(y_true).flatten()
        
        # Threshold if needed
        if jnp.max(y_pred) > 1.0 or jnp.min(y_pred) < 0.0:
            y_pred_binary = jnp.where(y_pred >= self.threshold, 1, 0)
        else:
            y_pred_binary = y_pred.astype(jnp.int32)
        
        self.tp += int(jnp.sum((y_pred_binary == 1) & (y_true == 1)))
        self.fn += int(jnp.sum((y_pred_binary == 0) & (y_true == 1)))
    
    def result(self) -> float:
        """Return the current recall."""
        if self.tp + self.fn == 0:
            return 0.0
        return float(self.tp / (self.tp + self.fn))
    
    def reset_state(self) -> None:
        """Reset the metric state."""
        self.tp = 0
        self.fn = 0


class AUC(Metric):
    """Computes the approximate AUC (Area Under the ROC Curve).
    
    Uses a simple approximation by computing all pairwise comparisons.
    For large datasets, this may be slow.
    
    Example:
        >>> metric = AUC()
        >>> predictions = jnp.array([0.1, 0.4, 0.35, 0.8, 0.9])
        >>> targets = jnp.array([0, 0, 1, 1, 1])
        >>> metric.update(predictions, targets)
        >>> auc = metric.result()
    """
    
    def __init__(self, name: str = "auc"):
        super().__init__(name)
        self.predictions = []
        self.targets = []
    
    def update(
        self,
        y_pred: jnp.ndarray,
        y_true: jnp.ndarray,
    ) -> None:
        """Update AUC metric.
        
        Args:
            y_pred: Predicted probabilities.
            y_true: True binary labels.
        """
        self.predictions.extend(jnp.asarray(y_pred).flatten().tolist())
        self.targets.extend(jnp.asarray(y_true).flatten().tolist())
    
    def result(self) -> float:
        """Return the current AUC."""
        if len(self.predictions) == 0:
            return 0.0
        
        predictions = jnp.array(self.predictions)
        targets = jnp.array(self.targets)
        
        # Find indices of positive and negative examples
        pos_indices = jnp.where(targets == 1)[0]
        neg_indices = jnp.where(targets == 0)[0]
        
        if len(pos_indices) == 0 or len(neg_indices) == 0:
            return 0.0
        
        # Compute pairwise comparisons
        pos_scores = predictions[pos_indices][:, jnp.newaxis]
        neg_scores = predictions[neg_indices]
        
        # Count how many times positive score > negative score
        comparisons = pos_scores > neg_scores
        auc = jnp.sum(comparisons) / (len(pos_indices) * len(neg_indices))
        
        return float(auc)
    
    def reset_state(self) -> None:
        """Reset the metric state."""
        self.predictions = []
        self.targets = []

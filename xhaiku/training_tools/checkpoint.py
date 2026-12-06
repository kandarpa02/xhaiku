from dataclasses import dataclass, field, asdict
from pathlib import Path
import pickle
import zipfile

from ..typing import PyTree


@dataclass
class Checkpoint:
    """Container for the state needed to resume a training run.

    A checkpoint stores model parameters along with optional optimizer and
    scheduler state, training progress, and arbitrary user-defined data.
    It can be updated incrementally, converted to a dictionary, and persisted
    to disk as a compressed, pickled archive.

    Attributes:
        params: Model parameters or other primary training state.
        optimizer_state: Optional state of the optimizer.
        scheduler_state: Optional state of the learning-rate scheduler or
            other training scheduler.
        step: Current training step.
        epoch: Current training epoch.
        extras: Additional application-specific state to persist.
        metadata: Descriptive metadata associated with the checkpoint.

    Checkpoints are saved as ``epoch_XXXX.zip`` files by default, or
    ``step_XXXXXXXX.zip`` files when ``prefix='step'`` is supplied to
    :meth:`save`. They can later be restored with :meth:`load`.

    Example:
        >>> checkpoint = Checkpoint(
        ...     params=params,
        ...     optimizer_state=optimizer_state,
        ...     step=1000,
        ...     epoch=10,
        ... )
        >>> path = checkpoint.save("checkpoints")
        >>> step_path = checkpoint.save("checkpoints", prefix="step")
        >>> restored = Checkpoint.load(step_path)
    """
    params: PyTree
    optimizer_state: PyTree | None = None
    scheduler_state: PyTree | None = None

    step: int = 0
    epoch: int = 0

    extras: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def update(
        self,
        *,
        params=None,
        optimizer_state=None,
        scheduler_state=None,
        step=None,
        epoch=None,
        extras=None,
    ):
        if params is not None:
            self.params = params

        if optimizer_state is not None:
            self.optimizer_state = optimizer_state

        if scheduler_state is not None:
            self.scheduler_state = scheduler_state

        if step is not None:
            self.step = step

        if epoch is not None:
            self.epoch = epoch

        if extras is not None:
            self.extras = extras

    def to_dict(self):
        return asdict(self)

    def save(self, directory, *, prefix="epoch"):
        """Save the checkpoint and return its path.

        The default filename remains ``epoch_XXXX.zip``. Use ``prefix='step'``
        for a global-step filename such as ``step_00001000.zip``.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if prefix == "epoch":
            filename = f"epoch_{self.epoch:04d}.zip"
        elif prefix == "step":
            filename = f"step_{self.step:08d}.zip"
        else:
            raise ValueError("prefix must be either 'epoch' or 'step'.")

        path = directory / filename

        data = pickle.dumps(self.to_dict())

        with zipfile.ZipFile(
            path,
            "w",
            compression=zipfile.ZIP_DEFLATED,
        ) as z:
            z.writestr("checkpoint.bin", data)

        return path

    @classmethod
    def load(cls, path):
        with zipfile.ZipFile(path, "r") as z:
            data = z.read("checkpoint.bin")

        state = pickle.loads(data)

        return cls(**state)
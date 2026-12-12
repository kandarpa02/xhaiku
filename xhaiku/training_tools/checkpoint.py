from dataclasses import dataclass, field, fields
from pathlib import Path
import pickle
import zipfile

from ..typing import PyTree


@dataclass
class Checkpoint:
    """Container for the state needed to resume a training run.

    A checkpoint stores model parameters along with optional optimizer state,
    training progress, and arbitrary user-defined data. It can be updated
    incrementally, converted to a dictionary, and persisted to disk as a
    compressed, pickled archive.

    Learning-rate schedule state is part of the optimizer state produced by
    Optax (for example, ``ScaleByScheduleState.count``), so it is saved and
    restored with ``optimizer_state`` automatically.

    Attributes:
        params: Model parameters or other primary training state.
        optimizer_state: Optional state of the optimizer, including any
            learning-rate schedule counters maintained by Optax.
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

    step: int = 0
    epoch: int = 0

    extras: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def update(
        self,
        *,
        params=None,
        optimizer_state=None,
        step=None,
        epoch=None,
        extras=None,
    ):
        if params is not None:
            self.params = params

        if optimizer_state is not None:
            self.optimizer_state = optimizer_state

        if step is not None:
            self.step = step

        if epoch is not None:
            self.epoch = epoch

        if extras is not None:
            self.extras = extras

    def to_dict(self):
        """Return the checkpoint fields as a dictionary.

        Values are kept as-is so pytrees such as the optimizer state retain
        their exact structure and types when pickled.
        """
        return {field_.name: getattr(self, field_.name) for field_ in fields(self)}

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
        """Load a checkpoint archive.

        Older archives may contain a ``scheduler_state`` entry from before
        Optax's optimizer state was treated as the canonical scheduler state.
        Unknown entries are ignored so those archives remain loadable.
        """
        with zipfile.ZipFile(path, "r") as z:
            data = z.read("checkpoint.bin")

        state = pickle.loads(data)

        if isinstance(state, cls):
            return state
        if not isinstance(state, dict):
            raise TypeError(
                "Checkpoint payload must be a dictionary of checkpoint fields."
            )

        field_names = {field_.name for field_ in fields(cls)}
        compatible_state = {
            name: value for name, value in state.items() if name in field_names
        }
        return cls(**compatible_state)

---
title: Concepts
description: Understand how xhaiku is designed.
---

# Concepts

These pages explain the design behind the public API. Read them after the
quick start when you want to understand what the trainer does internally, how
checkpoints are stored, and how metrics are updated.

<div class="grid cards" markdown>

-   **[Architecture](architecture.md)**

    ---

    The module layout and the flow from a Haiku module to a trained
    checkpoint.

-   **[Model transformation](model-transformation.md)**

    ---

    How `transform` initializes a module and what `Bucket.forward` accepts.

-   **[Training loop](training-loop.md)**

    ---

    The exact order of training, validation, metric updates, and checkpoint
    writes.

-   **[Metrics](metrics.md)**

    ---

    The metric lifecycle and the behavior of every built-in metric.

-   **[Checkpoints](checkpoints.md)**

    ---

    The checkpoint fields, file format, and serialization rules.

</div>

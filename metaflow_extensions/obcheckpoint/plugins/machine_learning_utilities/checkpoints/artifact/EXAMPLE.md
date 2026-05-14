# @artifact_checkpoint — Usage Guide

## Basic usage

`restore_artifact` handles both the cold-start (no checkpoint) and resume cases via
`default=` / `default_factory=`. No `is_loaded` guard is needed.

```python
from metaflow import FlowSpec, artifact_checkpoint, current, retry, step

class TrainFlow(FlowSpec):

    @retry(times=2)
    @artifact_checkpoint(policy="fresh")
    @step
    def train(self):
        self.epoch = current.checkpoint.restore_artifact("epoch", default=0)
        self.weights = current.checkpoint.restore_artifact(
            "weights", default_factory=lambda: init_weights()
        )

        for epoch in range(self.epoch, MAX_EPOCHS):
            self.weights, loss = train_one_epoch(self.weights, epoch)
            self.epoch = epoch + 1

            current.checkpoint.snapshot_artifact("epoch")
            current.checkpoint.snapshot_artifact("weights")
            current.checkpoint.save()

        self.next(self.end)
```

---

## `default=` vs `default_factory=`

Use `default=` for cheap scalars. Use `default_factory=` for anything expensive —
the factory is only called when no checkpoint is loaded, avoiding unnecessary work.

```python
# Good — scalar, evaluated immediately
self.epoch = current.checkpoint.restore_artifact("epoch", default=0)
self.best_loss = current.checkpoint.restore_artifact("best_loss", default=float("inf"))

# Good — expensive object, only constructed on cold start
self.weights = current.checkpoint.restore_artifact(
    "weights", default_factory=lambda: load_pretrained_weights()
)

# Bad — expensive object evaluated unconditionally even when checkpoint exists
weights = load_pretrained_weights()
self.weights = current.checkpoint.restore_artifact("weights", default=weights)
```

You cannot pass both — `restore_artifact` raises if both are provided.

---

## Composing with direct file writes

`snapshot_artifact` and direct file writes into `current.checkpoint.directory` are
independent — `save()` bundles everything in the directory together. Use this when
your framework writes its own files (e.g. `model.save_pretrained`).

```python
@retry(times=2)
@artifact_checkpoint(policy="fresh")
@step
def train(self):
    self.epoch = current.checkpoint.restore_artifact("epoch", default=0)

    ckpt_dir = current.checkpoint.directory

    for epoch in range(self.epoch, MAX_EPOCHS):
        ...
        self.epoch = epoch + 1

        # Python objects via manifest
        current.checkpoint.snapshot_artifact("epoch")

        # Framework file write alongside artifacts
        model.save_pretrained(ckpt_dir)

        # One save() registers everything
        current.checkpoint.save()
```

On restore, the directory contains both the manifest blobs and the framework files.

---

## Different snapshot frequencies

Snapshot cheap state every epoch and expensive state every N epochs. A single
`save()` per epoch registers whichever artifacts were most recently snapshotted.
On resume, each artifact independently restores to its own last-written value.

```python
for epoch in range(self.epoch, MAX_EPOCHS):
    ...
    self.epoch = epoch + 1

    # Light — every epoch
    current.checkpoint.snapshot_artifact("epoch")
    current.checkpoint.snapshot_artifact("best_loss")

    # Heavy — every 3 epochs
    if self.epoch % 3 == 0:
        current.checkpoint.snapshot_artifact("weights")
        current.checkpoint.snapshot_artifact("optimizer_state")

    current.checkpoint.save()
```

**Watch out:** if a crash occurs between two heavy checkpoints, `weights` and
`optimizer_state` will restore to the last heavy save, not the latest epoch. This
is intentional but means `epoch` and `optimizer_state["step"]` can be out of sync
on the first retry. Design your resume logic to handle this — re-derive any
secondary state from the restored artifacts rather than assuming they're in sync.

---

## `@parallel` steps

In `@parallel` steps `snapshot_artifact` silently no-ops on all workers except
rank 0. No guard is needed in user code — only the control task writes to the
manifest.

```python
@parallel
@retry(times=2)
@artifact_checkpoint(policy="fresh")
@step
def train(self):
    # All workers call this; only rank-0 actually writes
    current.checkpoint.snapshot_artifact("epoch")
    current.checkpoint.save()
```

Ensure that whatever rank-0 snapshots represents shared state (e.g. model weights
synced via DDP) — per-worker state will be silently dropped.

---

## Common mistakes

**Snapshotting without saving**

`snapshot_artifact` writes to the local temp directory. Until `save()` is called
that data is not persisted to the datastore — a crash before `save()` loses it.

```python
# Bad — snapshot but no save before potential crash
current.checkpoint.snapshot_artifact("epoch")
result = risky_operation()   # crashes here — snapshot is lost
current.checkpoint.save()

# Good — save immediately after snapshotting
current.checkpoint.snapshot_artifact("epoch")
current.checkpoint.save()
result = risky_operation()
```

**Restoring an artifact that was never snapshotted**

`restore_artifact` raises `CheckpointException` if a checkpoint is loaded but the
manifest is completely empty (e.g. the checkpoint was saved by the file-based API
with no `snapshot_artifact` calls). If mixing APIs, use `policy="none"` and check
`is_loaded` manually.

**Combining `@checkpoint` and `@artifact_checkpoint` on the same step**

These two decorators cannot decorate the same step — `@artifact_checkpoint` raises
at decoration time if `@checkpoint` is also present.

```python
# Bad — raises CheckpointException at flow validation
@checkpoint
@artifact_checkpoint(policy="fresh")
@step
def train(self): ...

# Good — use one or the other
@artifact_checkpoint(policy="fresh")
@step
def train(self): ...
```

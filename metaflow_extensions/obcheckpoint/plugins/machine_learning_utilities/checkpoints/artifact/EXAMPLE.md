# @artifact_checkpoint — Usage Guide

## Basic usage

`current.artifact_checkpoint.restore` handles both the cold-start (no checkpoint) and
resume cases via `default=` / `default_factory=`. No `is_loaded` guard is needed.

`current.artifact_checkpoint.snapshot()` is a transaction: artifacts added via
`.add()` inside the `with` block are only serialized and uploaded if the block exits
cleanly. If an exception is raised inside the block, nothing durable changes — the
transaction never happened.

```python
from metaflow import FlowSpec, artifact_checkpoint, current, retry, step

class TrainFlow(FlowSpec):

    @retry(times=2)
    @artifact_checkpoint(policy="fresh")
    @step
    def train(self):
        self.epoch = current.artifact_checkpoint.restore("epoch", default=0)
        self.weights = current.artifact_checkpoint.restore(
            "weights", default_factory=lambda: init_weights()
        )

        for epoch in range(self.epoch, MAX_EPOCHS):
            self.weights, loss = train_one_epoch(self.weights, epoch)
            self.epoch = epoch + 1

            with current.artifact_checkpoint.snapshot() as txn:
                txn.add("epoch")
                txn.add("weights")

        self.next(self.end)
```

Names known up front can skip the manual `.add()` calls:

```python
with current.artifact_checkpoint.snapshot("epoch", "weights"):
    pass
```

---

## `default=` vs `default_factory=`

Use `default=` for cheap scalars. Use `default_factory=` for anything expensive —
the factory is only called when no checkpoint is loaded, avoiding unnecessary work.

```python
# Good — scalar, evaluated immediately
self.epoch = current.artifact_checkpoint.restore("epoch", default=0)
self.best_loss = current.artifact_checkpoint.restore("best_loss", default=float("inf"))

# Good — expensive object, only constructed on cold start
self.weights = current.artifact_checkpoint.restore(
    "weights", default_factory=lambda: load_pretrained_weights()
)

# Bad — expensive object evaluated unconditionally even when checkpoint exists
weights = load_pretrained_weights()
self.weights = current.artifact_checkpoint.restore("weights", default=weights)
```

You cannot pass both — `restore` raises if both are provided.

---

## Composing with direct file writes

`.add()` and direct file writes into `current.artifact_checkpoint.directory` are
independent — the transaction's commit uploads everything in the directory together,
including files a framework wrote directly. Use this when your framework writes its
own files (e.g. `model.save_pretrained`).

**Caveat:** only `.add()`-managed artifacts are covered by the transaction's
rollback-on-exception guarantee. A direct file write is not staged by the
transaction — if the framework call itself throws partway through writing a file,
that partial file is not cleaned up. Keep direct file writes short-lived and put
anything you need real rollback semantics for through `.add()` instead.

```python
@retry(times=2)
@artifact_checkpoint(policy="fresh")
@step
def train(self):
    self.epoch = current.artifact_checkpoint.restore("epoch", default=0)

    ckpt_dir = current.artifact_checkpoint.directory

    for epoch in range(self.epoch, MAX_EPOCHS):
        ...
        self.epoch = epoch + 1

        with current.artifact_checkpoint.snapshot() as txn:
            # Python objects via manifest
            txn.add("epoch")

            # Framework file write alongside artifacts — not covered by rollback
            model.save_pretrained(ckpt_dir)
```

On restore, the directory contains both the manifest blobs and the framework files.

---

## Different snapshot frequencies

Snapshot cheap state every epoch and expensive state every N epochs by conditionally
calling `.add()` inside one transaction. On resume, each artifact independently
restores to its own last-written value.

```python
for epoch in range(self.epoch, MAX_EPOCHS):
    ...
    self.epoch = epoch + 1

    with current.artifact_checkpoint.snapshot() as txn:
        # Light — every epoch
        txn.add("epoch")
        txn.add("best_loss")

        # Heavy — every 3 epochs
        if self.epoch % 3 == 0:
            txn.add("weights")
            txn.add("optimizer_state")
```

**Watch out:** if a crash occurs between two heavy checkpoints, `weights` and
`optimizer_state` will restore to the last heavy commit, not the latest epoch. This
is intentional but means `epoch` and `optimizer_state["step"]` can be out of sync on
the first retry. Use `current.artifact_checkpoint.freshness("weights")` if you need
to detect this programmatically (see "Detecting stale artifacts" below) rather than
assuming co-restored artifacts are in sync.

---

## Separately-committed artifact groups (e.g. train loop + eval loop in one step)

Different sections of a step can each open their own transaction for the artifacts
they own — you don't need to wait for every artifact you might ever want to be ready
before committing:

```python
with current.artifact_checkpoint.snapshot("weights", "train_epoch"):
    pass  # committed as soon as the train loop has produced these

run_eval()

with current.artifact_checkpoint.snapshot("eval_metrics", "eval_epoch"):
    pass  # committed independently, once eval finishes
```

This means a crash during `run_eval()` still leaves the just-trained `weights`
durable — bundling everything into one transaction would have forced you to delay
committing `weights` until `eval_metrics` was also ready, so a crash unrelated to
training would lose otherwise-safe training progress.

---

## Detecting stale artifacts

The checkpoint directory is seeded from the previous attempt's full checkpoint at
task start and only ever grows within an attempt. If a code section that snapshots
some artifact is skipped — on a later attempt (a bug fix changed a guard condition,
a different random seed took a different branch) or a later iteration within the
same attempt (e.g. eval only runs every N epochs) — that artifact's manifest entry
silently keeps its old value. `restore()` returns it with no error.

`current.artifact_checkpoint.freshness(name)` reports whether `name` was part of the
most recently committed transaction:

```python
info = current.artifact_checkpoint.freshness("eval_metrics")
# {"generation": 3, "is_current": False}  <- some other artifact was committed
#                                             more recently than eval_metrics
```

Use this when you need to know that co-restored artifacts might not have been
written together, instead of assuming they're in sync — e.g. don't average
`eval_metrics` from an old generation into a decision based on newly-restored
`weights` without checking `is_current` first.

---

## `@parallel` steps

In `@parallel` steps `.add()` silently no-ops on all workers except rank 0. No guard
is needed in user code — only the control task writes to the manifest.

```python
@parallel
@retry(times=2)
@artifact_checkpoint(policy="fresh")
@step
def train(self):
    # All workers reach this; only rank-0 actually writes
    with current.artifact_checkpoint.snapshot("epoch"):
        pass
```

Ensure that whatever rank-0 snapshots represents shared state (e.g. model weights
synced via DDP) — per-worker state will be silently dropped.

---

## Common mistakes

**Adding an artifact but never committing the transaction**

Artifacts staged via `.add()` are only durable once the `with` block exits cleanly.
Raising inside the block — even after `.add()` — discards the staged writes.

```python
# Bad — the exception aborts the whole transaction; epoch is never persisted
with current.artifact_checkpoint.snapshot() as txn:
    txn.add("epoch")
    result = risky_operation()   # raises — nothing in this transaction is saved

# Good — do risky work before or after the transaction, not inside it
result = risky_operation()
with current.artifact_checkpoint.snapshot() as txn:
    txn.add("epoch")
```

**Restoring an artifact that was never snapshotted**

`restore` raises `CheckpointException` if a checkpoint is loaded but the manifest is
completely empty (e.g. the checkpoint was saved by the file-based API with no
`.add()` calls). If mixing APIs, use `policy="none"` and check `is_loaded` manually.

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

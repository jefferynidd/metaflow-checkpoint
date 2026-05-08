# Proposal: Implicit (Object-Based) Checkpointing for `@checkpoint`

**From:** Jeffery Ni (DoorDash, external Metaflow user)
**To:** Metaflow / Outerbounds maintainers
**Date:** April 28, 2026
**Related:** [`outerbounds/metaflow-checkpoint`](https://github.com/outerbounds/metaflow-checkpoint), [original design memo](https://docs.google.com/document/d/1nvXco_Q0tkeW5tZXhM5UcwZFaGGdkkeg8-lpkP1vsmU/edit?tab=t.0#heading=h.n8bxvzui98hq) (Sep 8 2024)

---

## TL;DR

- **Current API**: file-based — users manually manage a staging directory, outside the Metaflow mental model.
- **Proposal**: a new `@artifact_checkpoint` decorator (StepMutator + UserStepDecorator) that internally manages `@checkpoint` and exposes two new methods on `current.checkpoint` — `snapshot_artifact("name")` serializes a `self` attribute into the checkpoint directory; `restore_artifact("name", default=...)` reads it back and returns the value. `save()` and the file-based `@checkpoint` API are unchanged.
- **New parameters**: `store=` on the decorator controls storage backend. `restore_artifact()` accepts an optional `default` returned when the attribute is absent from the manifest.
- **Backward compatible**: both modes compose in the same step and checkpoint. Nothing is deprecated.
- **One hard dependency**: Differentiated Artifacts — PR #3117 (Netflix/metaflow, under review).
- **Load policy scope**: v1 targets `load_policy="fresh"` and `load_policy="none"` only. `eager` is intentionally deferred — it introduces significant complexity around code evolution across runs and can be added in a follow-up.
- **Unchanged**: all existing design decisions (scoping, `task_identifier`, distributed training).

---

## Background

The `@checkpoint` decorator is well-designed for large-scale training — the gap is ergonomic. Managing a staging directory and serializing to disk manually is a separate mental model that most users don't need. This proposal adds implicit checkpointing as a purely additive layer with no changes for existing users.

---

## The Core Tension

The original design memo identified four dimensions of flexibility:

| Dimension | Question | Current mechanism |
|---|---|---|
| **What** | Which artifacts to save | Everything in `current.checkpoint.directory` |
| **How** | Serialization | TAR/FILES format, pickle only |
| **When** | At what point in training | Whenever user writes to `current.checkpoint.directory` |
| **Where** | Storage backend | Metaflow datastore (S3/GCS/etc.) |

---

## What "Implicit" Means Here

**Current** — users write files to `current.checkpoint.directory`, then call `save()`:

```python
@checkpoint(load_policy="fresh")
@step
def train(self):
    ckpt_dir = current.checkpoint.directory
    if current.checkpoint.is_loaded:
        model = load_model(os.path.join(ckpt_dir, "model.pt"))
        start_epoch = load_epoch(ckpt_dir)

    for epoch in range(start_epoch, self.epochs):
        torch.save(model.state_dict(), os.path.join(ckpt_dir, "model.pt"))
        save_epoch(epoch, ckpt_dir)
        current.checkpoint.save(name="latest")
```

**Proposed** — `snapshot_artifact()` / `restore_artifact()` handle serialization; `save()` is unchanged:

```python
@checkpoint(load_policy="fresh")
@step
def train(self):
    model, optimizer = init_model()

    self.epoch = 0
    self.model_state = model.state_dict()
    self.optimizer_state = optimizer.state_dict()

    if current.checkpoint.is_loaded:
        self.epoch = current.checkpoint.restore_artifact("epoch", default=self.epoch)
        self.model_state = current.checkpoint.restore_artifact("model_state", default=self.model_state)
        self.optimizer_state = current.checkpoint.restore_artifact("optimizer_state", default=self.optimizer_state)
        model.load_state_dict(self.model_state)
        optimizer.load_state_dict(self.optimizer_state)

    for epoch in range(self.epoch, self.epochs):
        train_one_epoch(model, optimizer)
        self.epoch = epoch
        self.model_state = model.state_dict()
        self.optimizer_state = optimizer.state_dict()
        current.checkpoint.snapshot_artifact("epoch")
        current.checkpoint.snapshot_artifact("model_state")
        current.checkpoint.snapshot_artifact("optimizer_state")
        current.checkpoint.save(name="latest")
```

The **initialize-first** pattern (`default=self.attr`) handles code evolution cleanly: if an attribute is absent from an older checkpoint, the initialized value is used as the fallback with no additional guards needed.

Each `snapshot_artifact()` call updates only that attribute's manifest entry independently, enabling different-frequency snapshotting:

```python
for epoch in range(self.epoch, self.epochs):
    self.epoch = epoch
    self.model_state = model.state_dict()
    current.checkpoint.snapshot_artifact("epoch")
    current.checkpoint.snapshot_artifact("model_state")
    if epoch % 10 == 0:
        self.optimizer_state = optimizer.state_dict()
        current.checkpoint.snapshot_artifact("optimizer_state")
    current.checkpoint.save(name="latest")
```

---

## Addressing the Flexibility Concerns

### What is saved — one attribute per call

- `snapshot_artifact("name")` — serializes `self.name`, updates the manifest entry
- `restore_artifact("name")` — returns the deserialized value; raises if absent and no `default`
- `restore_artifact("name", default=value)` — returns `default` if attribute absent from manifest

```python
self.epoch = 0
self.model_state = model.state_dict()

if current.checkpoint.is_loaded:
    self.epoch = current.checkpoint.restore_artifact("epoch", default=self.epoch)
    self.model_state = current.checkpoint.restore_artifact("model_state", default=self.model_state)
```

### How it's saved — differentiated serialization

With Differentiated Artifacts (PR #3117):
- `snapshot_artifact()` dispatches to `SerializerStore.get_ordered_serializers()` per attribute
- `serialize()` is side-effect-free — returns bytes in memory; `snapshot_artifact()` writes them to `current.checkpoint.directory` independently of the Metaflow artifact store
- `metaflow-checkpoint` registers no serializers — user extension packages contribute type-aware serializers (PyTorch, NumPy, etc.) picked up automatically
- Pickle (priority 9999) is the universal fallback

### When it's saved — fully user-controlled

- `snapshot_artifact()` — call per attribute, whenever: every epoch, every N steps, conditionally
- `save()` — stamps directory state as a checkpoint; unchanged

### Where it's saved — `store=` on the decorator

```python
@checkpoint(load_policy="fresh", store="hf_hub")
@step
def train(self): ...
```

Both `snapshot_artifact()` and `save()` respect `store=`.

---

## Proposed API Sketch

```python
@retry(times=4)
@checkpoint(load_policy="fresh")
@step
def train(self):
    model, optimizer = init_model()

    self.epoch = 0
    self.model_state = model.state_dict()
    self.optimizer_state = optimizer.state_dict()

    if current.checkpoint.is_loaded:
        self.epoch = current.checkpoint.restore_artifact("epoch", default=self.epoch)
        self.model_state = current.checkpoint.restore_artifact("model_state", default=self.model_state)
        self.optimizer_state = current.checkpoint.restore_artifact("optimizer_state", default=self.optimizer_state)
        model.load_state_dict(self.model_state)
        optimizer.load_state_dict(self.optimizer_state)

    for epoch in range(self.epoch, self.epochs):
        train_one_epoch(model, optimizer)
        self.epoch = epoch
        self.model_state = model.state_dict()
        self.optimizer_state = optimizer.state_dict()
        current.checkpoint.snapshot_artifact("epoch")
        current.checkpoint.snapshot_artifact("model_state")
        current.checkpoint.snapshot_artifact("optimizer_state")
        current.checkpoint.save(name="latest")

    self.next(self.evaluate)
```

With a custom backend and different-frequency snapshotting:

```python
@checkpoint(load_policy="fresh", store="hf_hub")
@step
def train(self):
    model, optimizer = init_model()

    self.epoch = 0
    self.model_state = model.state_dict()
    self.optimizer_state = optimizer.state_dict()

    if current.checkpoint.is_loaded:
        self.epoch = current.checkpoint.restore_artifact("epoch", default=self.epoch)
        self.model_state = current.checkpoint.restore_artifact("model_state", default=self.model_state)
        self.optimizer_state = current.checkpoint.restore_artifact("optimizer_state", default=self.optimizer_state)
        model.load_state_dict(self.model_state)
        optimizer.load_state_dict(self.optimizer_state)

    for epoch in range(self.epoch, self.epochs):
        train_one_epoch(model, optimizer)
        self.epoch = epoch
        self.model_state = model.state_dict()
        current.checkpoint.snapshot_artifact("epoch")
        current.checkpoint.snapshot_artifact("model_state")
        if epoch % 10 == 0:
            self.optimizer_state = optimizer.state_dict()
            current.checkpoint.snapshot_artifact("optimizer_state")
        current.checkpoint.save(name="latest")
```

---

## Backward Compatibility

`save()` and the file-based API are unchanged. Both modes compose in the same directory; a single `save()` registers everything:

```python
@checkpoint(load_policy="fresh")
@step
def train(self):
    self.epoch = epoch_num
    self.best_loss = val_loss
    current.checkpoint.snapshot_artifact("epoch")
    current.checkpoint.snapshot_artifact("best_loss")

    model.save_pretrained(current.checkpoint.directory)
    current.checkpoint.save(name="latest")
```

`restore_artifact()` uses `__implicit_checkpoint__.json` (written by `snapshot_artifact()`) to identify which files map to `self` attributes. User-written files are not in the manifest and are never touched. Implicit files use a `__mf_` prefix to prevent collisions:

```
current.checkpoint.directory/
  __implicit_checkpoint__.json   ← manifest
  __mf_epoch.pkl                 ← self.epoch
  __mf_best_loss.pkl             ← self.best_loss
  model.safetensors              ← user-written, untouched
  config.json                    ← user-written, untouched
```

---

## Metaflow Updates Since Sep 2024

Worth adopting opportunistically — none are prerequisites.

- **task_step_completed_ctx + is_cloned (v2.19.23)**: exposes retry state via `is_cloned`, replacing fragile private-internals detection in `load_policy="fresh"`.
- **UserStepDecorators as StepMutators (v2.19.23)**: `@checkpoint` can inherit from both `UserStepDecorator` and `StepMutator`.
- **Custom Click parameter types (v2.19.22)**: `load_policy` can be a typed `click.ParamType` with tab-completion and parse-time validation.
- **Free-threaded Python (v2.19.15)**: relevant only if async checkpointing is pursued.

---

## Dependencies on Core Metaflow

### Differentiated Artifacts (hard blocker)

Without this, `snapshot_artifact()` falls back to pickle — workable for small objects, impractical for multi-GB model weights.

PR #3117 (`Netflix/metaflow`, under review) introduces `SerializerStore`:
- Priority-ordered dispatch: serializers implement `can_serialize` / `serialize` / `can_deserialize` / `deserialize`
- `serialize()` is side-effect-free — returns bytes in memory, caller decides where they go
- `metaflow-checkpoint` is a pure consumer; user extensions contribute type-aware serializers
- Pickle (priority 9999) is the universal fallback

---

## Open Questions for the Team

1. **Alignment on the UX direction**: is the team open to `snapshot_artifact()` / `restore_artifact()` as new helpers for object-based checkpointing, sitting on top of the existing file-based infrastructure?

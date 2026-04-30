# Proposal: Implicit (Object-Based) Checkpointing for `@checkpoint`

**From:** Jeffery Ni (DoorDash, external Metaflow user)
**To:** Metaflow / Outerbounds maintainers
**Date:** April 28, 2026
**Related:** [`outerbounds/metaflow-checkpoint`](https://github.com/outerbounds/metaflow-checkpoint), [original design memo](https://docs.google.com/document/d/1nvXco_Q0tkeW5tZXhM5UcwZFaGGdkkeg8-lpkP1vsmU/edit?tab=t.0#heading=h.n8bxvzui98hq) (Sep 8 2024)

---

## TL;DR

- **Current API**: file-based — users manually manage a staging directory, outside the Metaflow mental model.
- **Proposal**: two new helpers — `snapshot_artifacts()` serializes `self` attributes into the checkpoint directory; `restore_artifacts()` reads them back. `save()` and the file-based API are unchanged.
- **New parameters**: `store=` on the decorator controls storage backend; `include`/`exclude` on `snapshot_artifacts()` filter which attributes are saved.
- **Backward compatible**: both modes compose in the same step and the same checkpoint. Nothing is deprecated.
- **One hard dependency**: Differentiated Artifacts — PR #3117 (Netflix/metaflow, under review).
- **Unchanged**: all existing design decisions (scoping, load policies, `task_identifier`, distributed training).

---

## Background

The `@checkpoint` decorator is well-designed for large-scale training — scoping, load policies, and storage architecture are all sound. The gap is ergonomic: managing a staging directory and serializing to disk manually is a separate mental model that most users don't need.

This proposal adds **implicit, object-based checkpointing** as a purely additive layer — syntactic sugar for the 80% case, with no changes for existing users or power users.

---

## The Core Tension

The original design memo identified four dimensions of flexibility:

| Dimension | Question | Current mechanism |
|---|---|---|
| **What** | Which artifacts to save | Everything in `current.checkpoint.directory` |
| **How** | Serialization | TAR/FILES format, pickle only |
| **When** | At what point in training | Whenever user writes to `current.checkpoint.directory` |
| **Where** | Storage backend | Metaflow datastore (S3/GCS/etc.) |

A simpler API risks losing flexibility for the 20%. This proposal shows all four dimensions are preserved.

---

## What "Implicit" Means Here

**Current** — users write files to `current.checkpoint.directory`, then call `save()` to stamp the directory as a versioned checkpoint:

```python
@checkpoint(load_policy="fresh")
@step
def train(self):
    ckpt_dir = current.checkpoint.directory
    start_epoch = 0
    if current.checkpoint.is_loaded:
        model = load_model(os.path.join(ckpt_dir, "model.pt"))
        start_epoch = load_epoch(ckpt_dir)

    for epoch in range(start_epoch, self.epochs):
        torch.save(model.state_dict(), os.path.join(ckpt_dir, "model.pt"))
        save_epoch(epoch, ckpt_dir)
        current.checkpoint.save(name="latest")   # registers directory state
```

**Proposed** — `snapshot_artifacts()` and `restore_artifacts()` bridge `self` attributes into the same directory-based flow. `save()` is unchanged:

```python
@checkpoint(load_policy="fresh")
@step
def train(self):
    start_epoch = 0
    if current.checkpoint.is_loaded:
        # directory is auto-populated by the load policy
        current.checkpoint.restore_artifacts()     # reads self from directory
        model.load_state_dict(self.model_state)
        start_epoch = self.epoch + 1

    for epoch in range(start_epoch, self.epochs):
        self.epoch = epoch
        self.model_state = model.state_dict()
        self.optimizer_state = optimizer.state_dict()
        current.checkpoint.snapshot_artifacts()    # serializes self into directory
        current.checkpoint.save(name="latest")     # registers directory state
```

`snapshot_artifacts()` / `restore_artifacts()` handle `self` ↔ directory serialization. `save()` stamps the directory — unchanged. On resume, the load policy auto-populates the directory; `restore_artifacts()` reads attributes back from it.

---

## Addressing the Flexibility Concerns

### What is saved — inferred from `self`, with optional override

All public `self` attributes are snapshotted automatically. `include` / `exclude` parameters provide per-call control:

```python
current.checkpoint.snapshot_artifacts(exclude=["large_intermediate_tensor"])
```

### How it's saved — differentiated serialization

Today everything is pickled. For large ML objects (PyTorch state dicts, NumPy arrays) this is slow and produces large blobs — the core gap `snapshot_artifacts()` exposes.

With Differentiated Artifacts (PR #3117):
- `snapshot_artifacts()` calls `SerializerStore.get_ordered_serializers()` per attribute and dispatches to the first matching serializer
- `serialize()` is side-effect-free — returns bytes in memory; `snapshot_artifacts()` writes them to `current.checkpoint.directory` independently of the normal Metaflow artifact store
- `metaflow-checkpoint` registers no serializers — user extension packages contribute type-aware serializers (PyTorch, NumPy, etc.) that are picked up automatically

### When it's saved — fully user-controlled

`snapshot_artifacts()` and `save()` are independent calls:

- **`snapshot_artifacts()`** — serializes `self` into the directory. Call whenever: every epoch, every N steps, conditionally.
- **`save()`** — stamps directory state as a checkpoint. Unchanged.

Users control timing of both independently, same as the file-based API.

### Where it's saved — `store=` on the decorator

All artifacts in a checkpoint land in the same location — storage is a per-checkpoint concern, not per-artifact. A new `store=` decorator parameter controls the backend:

```python
@checkpoint(load_policy="fresh", store="hf_hub")
@step
def train(self): ...
```

Both `snapshot_artifacts()` and `save()` respect `store=`.

---

## Proposed API Sketch

```python
@retry(times=4)
@checkpoint(load_policy="fresh")
@step
def train(self):
    model, optimizer = init_model()

    start_epoch = 0
    if current.checkpoint.is_loaded:
        current.checkpoint.restore_artifacts()
        model.load_state_dict(self.model_state)
        optimizer.load_state_dict(self.optimizer_state)
        start_epoch = self.epoch + 1

    for epoch in range(start_epoch, self.epochs):
        self.epoch = epoch
        self.model_state = model.state_dict()
        self.optimizer_state = optimizer.state_dict()
        current.checkpoint.snapshot_artifacts()
        current.checkpoint.save(name="latest")

    self.next(self.evaluate)
```

With optional attribute filtering and custom backend:

```python
@checkpoint(load_policy="fresh", store="hf_hub")
@step
def train(self):
    ...
    current.checkpoint.snapshot_artifacts(
        exclude=["large_intermediate_tensor"],
    )
    current.checkpoint.save(name="latest")
```

---

## Backward Compatibility

`save()` and the file-based API are unchanged. Both modes compose naturally — `snapshot_artifacts()` and user-written files both land in the same directory; a single `save()` registers everything:

```python
@checkpoint(load_policy="fresh")
@step
def train(self):
    self.epoch = epoch_num
    self.best_loss = val_loss
    current.checkpoint.snapshot_artifacts()        # self attrs → directory

    model.save_pretrained(current.checkpoint.directory)  # files → directory
    current.checkpoint.save(name="latest")         # registers everything
```

`restore_artifacts()` uses a manifest file (`__implicit_checkpoint__.json`) written by `snapshot_artifacts()` to know exactly which files map to `self` attributes. User-written files are not in the manifest and are ignored — no ambiguity:

```
current.checkpoint.directory/
  __implicit_checkpoint__.json   ← manifest written by snapshot_artifacts()
  epoch.pkl                      ← self.epoch
  model_state.pkl                ← self.model_state
  model.pt                       ← user-written, untouched by restore_artifacts()
```

---

## Metaflow Updates Since Sep 2024

Worth adopting opportunistically — none are prerequisites.

- **task_step_completed_ctx + is_cloned (v2.19.23)**: unified hook that directly exposes retry state via `is_cloned`, replacing fragile private-internals detection that `load_policy="fresh"` currently depends on.
- **UserStepDecorators as StepMutators (v2.19.23)**: `@checkpoint` can now inherit from both `UserStepDecorator` and `StepMutator` in a single class.
- **Custom Click parameter types (v2.19.22)**: `load_policy` can be a typed `click.ParamType` with tab-completion and parse-time validation.
- **Free-threaded Python (v2.19.15)**: relevant only if async checkpointing is pursued — background saves would need proper sync primitives.

---

## Dependencies on Core Metaflow

### Differentiated Artifacts (hard blocker)

Without this, `snapshot_artifacts()` falls back to pickle — workable for small objects, impractical for multi-GB model weights.

PR #3117 (`Netflix/metaflow`, under review) introduces `SerializerStore`:
- Priority-ordered dispatch: serializers implement `can_serialize` / `serialize` / `can_deserialize` / `deserialize`
- `serialize()` is side-effect-free — returns bytes in memory, caller decides where they go
- `metaflow-checkpoint` is a pure consumer; user extensions contribute type-aware serializers
- Pickle (priority 9999) is the universal fallback

With PR #3117 merged, `@checkpoint` becomes a thin policy layer (namespace + load policy + task identity) on top of core serialization rather than a parallel storage stack. Serialization strategy only — storage backend is handled separately by `store=`.

---

## Open Questions for the Team

1. **Alignment on the UX direction**: is the team open to `snapshot_artifacts()` / `restore_artifacts()` as new helpers for object-based checkpointing, sitting on top of the existing file-based infrastructure?

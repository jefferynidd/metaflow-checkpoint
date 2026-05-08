# Implementation Notes: Implicit Checkpointing

---

## API Surface

### Decorator — `@artifact_checkpoint`

```python
@artifact_checkpoint(policy="fresh")
@step
def train(self): ...
```

`@artifact_checkpoint` is a **new decorator**, implemented as both a `StepMutator` and `UserStepDecorator`. This keeps `@checkpoint` unchanged for existing file-based users.

**How it works**:
- At deploy time (`StepMutator.mutate`): injects `@checkpoint(load_policy=policy)` onto the step. Users never write `@checkpoint` alongside `@artifact_checkpoint`.
- At execution time (`UserStepDecorator`): wires up `current.checkpoint.restore_artifact` and `current.checkpoint.snapshot_artifact`.
- `duplicates=IGNORE` on the injected `@checkpoint` so that if a user explicitly adds `@checkpoint` themselves, their version takes precedence.

**Parameters**:
- `policy` — `"fresh"` or `"none"`. v1 only. `eager` is intentionally deferred (see Load Policy Scope).
- `store=` — storage backend, carried through to the underlying `@checkpoint`.

**Reference**: [Metaflow Mutators](https://docs.metaflow.org/metaflow/composing-flows/mutators)

---

### `current.checkpoint.restore_artifact(name, *, default=..., default_factory=...)`

Reads the named attribute from the checkpoint manifest and returns its value.

**Behavior**:
- Checkpoint loaded + `name` in manifest → return deserialized value
- Checkpoint loaded + `name` absent from manifest → return `default` or call `default_factory()`
- No checkpoint loaded → return `default` or call `default_factory()`
- No checkpoint loaded + no default provided → raise with a clear error

No `if current.checkpoint.is_loaded:` guard required. The function handles the not-loaded case via the default, making the guard optional.

**Parameters**:
- `default` — evaluated eagerly. Use for cheap scalars (`0`, `None`, `""`).
- `default_factory` — zero-argument callable, evaluated lazily only when the default is needed. Use for expensive values. Mutually exclusive with `default`.

```python
# cheap scalar
self.epoch = current.checkpoint.restore_artifact("epoch", default=0)

# pre-initialized — references already-computed value, no re-computation
self.epoch = 0
self.epoch = current.checkpoint.restore_artifact("epoch", default=self.epoch)

# lazy — only called when attr is absent or no checkpoint loaded
self.model_state = current.checkpoint.restore_artifact(
    "model_state", default_factory=lambda: model.state_dict()
)
```

---

### `current.checkpoint.snapshot_artifact(name)`

Serializes `self.{name}` to `current.checkpoint.directory` and updates the manifest.

**Behavior**:
- Reads `getattr(self, name)` — raises `AttributeError` if not set
- Serializes via `SerializerStore` (PR #3117); falls back to pickle
- Writes to `{directory}/__mf_{name}.{ext}` (namespaced to avoid collision with user files)
- Updates `__implicit_checkpoint__.json` atomically
- No-op for non-rank-0 workers in `@parallel` steps

---

### `current.checkpoint.save()`

Unchanged from the current file-based API. Stamps the current directory state as a versioned checkpoint. Called after all `snapshot_artifact` calls for an epoch.

---

## Call Patterns

### Standard training loop

```python
@artifact_checkpoint(policy="fresh")
@step
def train(self):
    model, optimizer = init_model()

    self.epoch = current.checkpoint.restore_artifact("epoch", default=0)
    self.model_state = current.checkpoint.restore_artifact(
        "model_state", default_factory=lambda: model.state_dict()
    )
    self.optimizer_state = current.checkpoint.restore_artifact(
        "optimizer_state", default_factory=lambda: optimizer.state_dict()
    )
    model.load_state_dict(self.model_state)
    optimizer.load_state_dict(self.optimizer_state)

    for epoch in range(self.epoch, self.max_epochs):
        train_one_epoch(model, optimizer)
        self.epoch = epoch
        self.model_state = model.state_dict()
        self.optimizer_state = optimizer.state_dict()
        current.checkpoint.snapshot_artifact("epoch")
        current.checkpoint.snapshot_artifact("model_state")
        current.checkpoint.snapshot_artifact("optimizer_state")
        current.checkpoint.save()
```

### Composing with file-based writes

```python
current.checkpoint.snapshot_artifact("epoch")
current.checkpoint.snapshot_artifact("best_loss")
model.save_pretrained(current.checkpoint.directory)
current.checkpoint.save()
```

### Different-frequency snapshotting

```python
for epoch in range(self.epoch, self.max_epochs):
    self.epoch = epoch
    self.model_state = model.state_dict()
    current.checkpoint.snapshot_artifact("epoch")
    current.checkpoint.snapshot_artifact("model_state")
    if epoch % 10 == 0:
        self.optimizer_state = optimizer.state_dict()
        current.checkpoint.snapshot_artifact("optimizer_state")
    current.checkpoint.save()
```

---

## Load Policy Scope

v1 supports `policy="fresh"` and `policy="none"` only.

- `fresh` — loads the most recent checkpoint from the current run on retry. The common case for training loops.
- `none` — no automatic loading. User handles checkpoint loading manually via `current.checkpoint.directory`. Needed for migration scenarios (switching from file-based to implicit, attribute renames/type changes).
- `eager` — **soft-blocked for v1**. Eager loads across runs introduce significant complexity around code evolution (attribute added/removed/renamed between the source run and the retry). Revisit after v1 ships.

---

## Manifest Format

File: `__implicit_checkpoint__.json` in `current.checkpoint.directory`.

Written atomically: write to a temp file in the same directory, then `rename()`. POSIX rename is atomic.

```json
{
  "epoch": {"file": "__mf_epoch.pkl", "serializer": "pickle", "obj_type": "int"},
  "model_state": {"file": "__mf_model_state.safetensors", "serializer": "torch_state_dict", "obj_type": "OrderedDict"},
  "optimizer_state": {"file": "__mf_optimizer_state.pkl", "serializer": "pickle", "obj_type": "dict"}
}
```

---

## File Naming

Implicit attribute files use a `__mf_` prefix to prevent collisions with user-written files:

```
current.checkpoint.directory/
  __implicit_checkpoint__.json
  __mf_epoch.pkl
  __mf_model_state.safetensors   ← extension determined by serializer
  model.safetensors              ← user-written, untouched by restore_artifact
  config.json                    ← user-written, untouched by restore_artifact
```

---

## Serialization

Uses `SerializerStore` from Differentiated Artifacts (PR #3117, Netflix/metaflow).

```python
from metaflow.datastore.artifacts.serializer import SerializerStore

for s in SerializerStore.get_ordered_serializers():
    if s.can_serialize(obj):
        blobs, metadata = s.serialize(obj)
        break
```

- `metaflow-checkpoint` registers no serializers — pure consumer
- Type-aware serializers (PyTorch, NumPy, etc.) contributed by user extension packages via `ARTIFACT_SERIALIZERS_DESC`
- Pickle (priority 9999) is the universal fallback

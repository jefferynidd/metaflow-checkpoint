# Edge Cases: Implicit Checkpointing State Management

**API shape**:
Simplified to be able to accommodate current usage patterns with saving + loading.

- `snapshot_artifact("name")` — serializes `self.name` to the directory; updates the manifest
- `restore_artifact("name")` — returns value from manifest; raises if absent and no default
- `restore_artifact("name", default=value)` — returns `default` if attribute absent from manifest

**Idiomatic pattern**:
```python
self.epoch = 0
self.model_state = model.state_dict()

if current.checkpoint.is_loaded:
    self.epoch = current.checkpoint.restore_artifact("epoch", default=self.epoch)
    self.model_state = current.checkpoint.restore_artifact("model_state", default=self.model_state)
```

---

## 1. Non-Serializable Objects

**Exists in current API**: No — users call `torch.save` / `json.dump` directly and get errors from those libraries. The framework never serializes on their behalf.

```python
self.file_handle = open("log.txt", "w")
current.checkpoint.snapshot_artifact("file_handle")  # fails at runtime
```

Pickle raises for file handles, locks, generators, and open sockets. The failure happens at call time, not at step definition time.

**Workaround**:
- *Code*: Catch per-attribute and raise a clear error: `"Cannot serialize 'file_handle' (type: TextIOWrapper)"`.
- *Documentation*: Common non-serializable types: file handles, thread locks, loggers, database connections.

---

## 2. Snapshot Called Before Attribute Is Set

**Exists in current API**: No — no concept of `self` attributes in the file-based API; users write files explicitly.

```python
current.checkpoint.snapshot_artifact("epoch")  # self.epoch doesn't exist yet
self.epoch = 0
```

Raises an immediate `AttributeError` at the call site.

**Workaround**:
- *Documentation*: Call `snapshot_artifact` after attributes are assigned for that step.

---

## 3. Snapshot and `save()` at Different Frequencies

**Exists in current API**: Yes — users can write files at one frequency and call `save()` at another. Same behavior.

```python
for epoch in range(...):
    current.checkpoint.snapshot_artifact("epoch")
    current.checkpoint.snapshot_artifact("model_state")  # every epoch
    if epoch % 10 == 0:
        current.checkpoint.save(name="latest")           # every 10 epochs
```

The registered checkpoint reflects state at `save()` time, not at last snapshot.

**Workaround**:
- *Documentation*: Call `snapshot_artifact` and `save` at the same logical point per epoch.

---

## 4. State Changes Between Snapshot and `save()`

**Exists in current API**: Yes — users can write a file, mutate state, then call `save()`. Same behavior.

```python
current.checkpoint.snapshot_artifact("epoch")  # captures self.epoch = 5
self.epoch = 6
current.checkpoint.save(name="latest")         # manifest says epoch = 5
```

On restore, `restore_artifact("epoch")` returns `5`.

**Workaround**:
- *Documentation*: Snapshot and save at the same logical point — before incrementing counters.

---

## 5. Mixed Checkpoint Types Across Attempts

**Exists in current API**: No — specific to the implicit manifest. File-based checkpoints have no manifest to be missing.

Attempt 0 uses file-based checkpointing (no manifest). Attempt 1 calls `restore_artifact()`.

```python
if current.checkpoint.is_loaded:
    self.epoch = current.checkpoint.restore_artifact("epoch")  # no manifest → error
```

**Workaround**:
- *Code*: Raise a clear error: `"Checkpoint has no implicit manifest — use the file-based API via current.checkpoint.directory"`.
- *Documentation*: When switching from file-based to implicit, use `load_policy="none"` for the transition attempt.

---

## 6. `eager` + New Attribute Added in Code

**Exists in current API**: No — no manifest concept; users handle file existence manually.

```python
# Attempt 0 checkpoint: {epoch, model_state}
# New code adds optimizer_state

self.optimizer_state = optimizer.state_dict()
if current.checkpoint.is_loaded:
    self.optimizer_state = current.checkpoint.restore_artifact("optimizer_state", default=self.optimizer_state)
    # not in old manifest → returns initialized default
```

Handled gracefully by initialize-first + `default=self.attr`. No additional guards needed.

---

## 7. `eager` Scoping to Wrong Step

**Exists in current API**: Yes — `task_identifier` scoping is an existing concern in both APIs.

If two steps share a `task_identifier` namespace, `eager` could load a checkpoint from the wrong step.

**Workaround**:
- *Code*: Verify `task_identifier` + step name are both in checkpoint path construction.

---

## 8. File Name Collision With User Files

**Exists in current API**: No — users control all writes in the file-based API; there are no implicit writes to collide with.

`snapshot_artifact("model_state")` and a user-written `model_state.pkl` in the same directory — the manifest points to the wrong content.

**Workaround**:
- *Code*: Write implicit files with a `__mf_` prefix (`__mf_model_state.pkl`). Manifest references the prefixed names. User files can never collide.

---

## 9. `@parallel` Workers All Calling `snapshot_artifact()`

**Exists in current API**: Yes — multiple workers writing to the same directory is already a race condition in the file-based API.

All workers share the checkpoint directory. Concurrent calls race to write the manifest.

**Workaround**:
- *Code*: No-op inside `snapshot_artifact()` for non-rank-0 workers: `if current.parallel.node_index != 0: return`.
- *Documentation*: Only rank 0 should call snapshot/restore methods.

---

## 10. Attribute Renamed Between Attempts

**Exists in current API**: Analog — equivalent to renaming the file written/read between attempts (`model.pt` → `model_v2.pt`).

```python
# Attempt 0: snapshotted "loss"
# Attempt 1: restores "train_loss" → not in manifest → returns default
```

The old value is not recovered. No automatic migration is possible.

**Workaround**:
- *Documentation*: Options — (a) temporarily read the old name, (b) use `load_policy="none"` and migrate manually, (c) accept reinitialization.

---

## 11. Attribute Type Changed Between Attempts

**Exists in current API**: Analog — equivalent to changing the serialization format of a file between attempts.

```python
# Attempt 0: self.metrics = {"loss": 0.5}
# Attempt 1: self.metrics = Metrics()
# restore_artifact returns dict — Metrics() API calls fail
```

**Workaround**:
- *Code*: Surface `SerializationMetadata.obj_type` in the error: `"Restored 'metrics' as dict, expected Metrics"`.
- *Documentation*: Same migration options as a rename.

---

## 12. Partially Written Manifest

**Exists in current API**: No — no manifest in the file-based API. Partially written user files are an analogous concern but the user's responsibility.

Crash mid-write of `__implicit_checkpoint__.json` produces corrupt JSON.

**Workaround**:
- *Code*: Write atomically — write to a temp file, then `rename()`. POSIX rename is atomic.

---

## 13. `restore_artifact()` Called When `is_loaded=False`

**Exists in current API**: Analog — equivalent to reading from `current.checkpoint.directory` when no checkpoint is loaded (empty or nonexistent directory).

```python
self.epoch = current.checkpoint.restore_artifact("epoch")  # no checkpoint loaded
```

**Workaround**:
- *Code*: Raise immediately: `"restore_artifact() called but no checkpoint is loaded"`.
- *Documentation*: Always guard with `if current.checkpoint.is_loaded`.

---

## 14. Crash Between `snapshot_artifact()` and `save()`

**Exists in current API**: Yes — already present and already handled correctly by the existing architecture.

Files are written but no checkpoint is registered. On retry, the load policy loads the previous *registered* checkpoint — not raw directory state. In-progress files are never used.

---

## Summary

| Edge Case | Exists in current API | Severity | Mitigation |
|---|---|---|---|
| Non-serializable object | No | High | Clear per-attribute error naming type |
| Snapshot before attr is set | No | High | Immediate `AttributeError` |
| snapshot/save frequency mismatch | Yes | Low | Documentation |
| State changes between snapshot and save | Yes | Low | Documentation |
| Mixed implicit/explicit checkpoint types | No | High | Clear error + `load_policy="none"` for transition |
| eager + new attribute added | No | Medium | initialize-first + `default=self.attr` |
| eager scoping to wrong step | Yes | Low | Verify `task_identifier` + step name scoping |
| File name collision | No | High | `__mf_` prefix in implementation |
| `@parallel` workers racing | Yes | High | Built-in rank-0 guard |
| Attribute renamed between attempts | Analog | Medium | Manual migration or `load_policy="none"` |
| Attribute type changed between attempts | Analog | Medium | `obj_type` in error message |
| Partial manifest write | No | Low | Atomic write (temp + rename) |
| restore_artifact without is_loaded | Analog | Medium | Clear error + documentation |
| Crash between snapshot and save | Yes | Low | Already handled by architecture |
# Notes: Differentiated Artifacts PR (#3117) vs. Implicit Checkpointing Proposal

**PR**: https://github.com/Netflix/metaflow/pull/3117
**Reviewed**: 2026-04-29
**Scope**: Does this PR unblock `snapshot_artifacts()` / `restore_artifacts()` as proposed?

---

## What the PR Adds

A pluggable serializer framework under `metaflow/datastore/artifacts/`:

- **`ArtifactSerializer`** — abstract base class. Subclasses implement four methods:
  - `can_serialize(obj) -> bool` — whether this serializer handles the object
  - `can_deserialize(metadata) -> bool` — whether it can reconstruct from stored metadata
  - `serialize(obj, format) -> (List[SerializedBlob], SerializationMetadata)`
  - `deserialize(data, metadata, format) -> obj`
- **`SerializerStore`** — central registry. Iterates registered serializers in priority order, calls `can_serialize(obj)`, dispatches to the first match.
- **`SerializationMetadata`** — namedtuple stored alongside blobs: `obj_type`, `size`, `encoding`, `serializer_info`. This is what `can_deserialize` inspects to pick the right deserializer on load.
- **`SerializedBlob`** — a blob of bytes, or a reference to already-stored data (`is_reference=True`).
- **`PickleSerializer`** — registered at priority 9999 (lowest). `can_serialize` returns `True` unconditionally — universal fallback.
- **Lazy import mechanism** — serializers declare optional dependencies via `setup_imports()`. The import interceptor retries activation when those modules become importable, so e.g. a `TorchSerializer` only activates when `torch` is on the path.
- **Registration via `ARTIFACT_SERIALIZERS_DESC`** — extension packages contribute serializers through this key in their plugin init file, same pattern as other Metaflow extension points.
- **`task_datastore.py` integration** — `self.x = value` now routes through `SerializerStore` rather than calling pickle directly.

---

## Fit with the Proposal

**Good fit overall.** The PR is exactly the `SerializerRegistry` described as the hard blocker. Key points:

### `snapshot_artifacts()` can be a thin wrapper
Instead of owning any serialization logic, `snapshot_artifacts()` iterates `self.__dict__`, calls `SerializerStore.serialize(value, format=STORAGE)` per attribute, and writes the resulting blobs to `current.checkpoint.directory`. The `SerializationMetadata` returned per attribute is stored in the manifest (`__implicit_checkpoint__.json`) alongside blob filenames — this is what `restore_artifacts()` uses to dispatch the right deserializer.

### `restore_artifacts()` dispatches via metadata
`restore_artifacts()` reads the manifest, calls `SerializerStore.deserialize(blobs, metadata, format=STORAGE)` per attribute, and `setattr`s the result onto `self`. No hardcoded format assumptions — the metadata drives dispatch.

### `metaflow-checkpoint` is a pure consumer — and serialization is decoupled from storage

`metaflow-checkpoint` does not register any serializers. `snapshot_artifacts()` calls `SerializerStore.serialize(value)` per attribute and gets back whatever the user's registered serializers produce. Users or their own extension packages contribute serializers (e.g., a `TorchStateDictSerializer`) via `ARTIFACT_SERIALIZERS_DESC` — `metaflow-checkpoint` has no knowledge of specific types. Dispatch is fully transparent.

Critically, **serialization and storage are decoupled**. `serialize()` is side-effect-free — it returns `(List[SerializedBlob], SerializationMetadata)` in memory and performs no I/O. In `task_datastore.py`, the blob bytes are then yielded to a content-addressed store (`_ca_store.save_blobs()`). `snapshot_artifacts()` can call the same `SerializerStore.serialize(value)` and write `blobs[0].value` to `current.checkpoint.directory` instead — the checkpoint's own storage backend handles where the directory ends up in S3/GCS, completely independent of the Metaflow artifact store path.

The same applies on load: `restore_artifacts()` reads bytes back from the checkpoint directory and calls `SerializerStore.deserialize([bytes], metadata)` — same call, different source of bytes.

`SerializerStore` is exported from `metaflow/datastore/artifacts/__init__.py` as part of the public API surface, importable as:
```python
from metaflow.datastore.artifacts import SerializerStore
```
It is bootstrapped at Metaflow startup (`plugins/__init__.py`), so by the time any task code runs the store is already active. Confirmed by the PR author — see Q3.

### Pickle fallback is already there
For attributes that no custom serializer handles, `PickleSerializer` catches them. `snapshot_artifacts()` degrades gracefully if no custom serializers are registered — it works today, just inefficiently for large tensors.

---

## Open Questions — Status

**Q1: Multi-blob output — RESOLVED**
Confirmed by PR author: `List[SerializedBlob]` is intentionally multi-blob ready for chunked outputs (sharded tensors, Arrow, model weights). V1 datastore only persists the first blob — multi-blob storage is a deliberate follow-up scoped out of this PR. The author noted willingness to prioritize it if it becomes blocking for checkpointing.

Not blocking. Workaround: consolidate into a single blob (e.g. `torch.save` entire state dict into one buffer). The manifest maps cleanly as `attr_name → {format, filename}` one-to-one under this constraint.

---

**Q2: `is_reference=True` blobs — RESOLVED**
Confirmed by PR author: `is_reference=True` is **intra-datastore only**. The string value is a key into Metaflow's `ContentAddressedStore`, used for dedup at load time. It has no concept of external stores.

For pointing at external storage (e.g., a GCP bucket), the correct pattern is a normal blob whose bytes contain the URI/handle — the serializer's `deserialize()` fetches from that external location. Keeps auth and lifecycle under the serializer's control:

```python
# serialize: save to GCP, return path as blob bytes
blobs = [SerializedBlob(gcp_path.encode())]

# deserialize: receive path, fetch from GCP
uri = data[0].decode()
return fetch_from_gcp(uri)
```

Note: the PR author confirmed the pattern in principle; explicit confirmation of the GCP shape specifically is still pending a response.

---

**Q3: Calling `SerializerStore` directly from an extension — RESOLVED**
Confirmed by PR author with a direct usage example:

```python
from metaflow.datastore.artifacts.serializer import SerializerStore

# serialize
for s in SerializerStore.get_ordered_serializers():
    if s.can_serialize(obj):
        blobs, metadata = s.serialize(obj)
        break

# deserialize from your own storage
for s in SerializerStore.get_ordered_serializers():
    if s.can_deserialize(metadata):
        return s.deserialize([blob], metadata)
```

You hand blobs to whatever storage backend you want — checkpoint directory, separate S3 path, etc. This is the intended usage pattern for extension packages.

---

**Q4: Priority range convention for custom serializers — OPEN**
`PickleSerializer.PRIORITY = 9999` is the fallback floor. No confirmation yet on a recommended range for extension serializers.

→ **Line comment on `PickleSerializer.PRIORITY = 9999` (pickle_serializer.py line 23).** Ask: is there a recommended priority range for extension serializers, or is the only convention "stay below 9999"?

---

## Extension Registration — What the PR Shows

The PR does not include an end-to-end example for an external extension package. The registration pattern is assembled from the test suite and `plugins/__init__.py`:

Extensions register serializers by declaring `ARTIFACT_SERIALIZERS_DESC` in their plugin init file:
```python
ARTIFACT_SERIALIZERS_DESC = [
    ("torch_state_dict", ".serializers.torch_serializer.TorchStateDictSerializer"),
]
```
`SerializerStore.bootstrap()` walks all installed extensions for this key at Metaflow startup.

**`metaflow-checkpoint` does not register any serializers.** Serializer registration is entirely the responsibility of the user's own extension packages (or core Metaflow built-ins). `metaflow-checkpoint` is a pure consumer: `snapshot_artifacts()` calls `SerializerStore.serialize(value)` per attribute and gets back whatever the user's registered serializers (or the pickle fallback) produce. No knowledge of specific serializers — dispatch is transparent.

This means `snapshot_artifacts()` / `restore_artifacts()` require no changes as new serializers are added by users or the ecosystem. The only thing `metaflow-checkpoint` needs from this PR is the ability to call `SerializerStore` directly from extension code — which is what Q3 is about.

**What the PR does NOT show**: No example of an extension's full plugin init file, no worked example of a non-trivial serializer with `setup_imports`, and no documentation on how `SerializerStore` should be called by extension code outside `task_datastore`. The test suite uses `bootstrap_entries()` directly. This makes Q3 (direct `SerializerStore` access from extension code) the most important question to resolve before implementing `snapshot_artifacts()`.

---

## Summary

The PR unblocks the proposal as described. `snapshot_artifacts()` / `restore_artifacts()` become thin wrappers over `SerializerStore` — no custom serialization logic needed in `@checkpoint` itself. Custom serializers for ML types (PyTorch, numpy, etc.) register via the standard extension point. The pickle fallback ensures correctness before custom serializers exist.
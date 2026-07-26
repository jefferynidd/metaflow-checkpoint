"""
Manifest management, serialization, and the ArtifactCurrentCheckpointer for
artifact-based (implicit) checkpointing.

Artifacts are serialized to `current.artifact_checkpoint.directory` using the `__mf_`
prefix to avoid collisions with user-written files, and tracked via an atomic JSON
manifest. Writes go through `SnapshotTransaction` (see `ArtifactCurrentCheckpointer.snapshot`)
so that a `with` block is the actual commit boundary: nothing durable changes unless
the block exits cleanly.
"""

import json
import os
import pickle
import shutil
import tempfile
from typing import Any, Callable, Dict, Optional

from ..exceptions import CheckpointException

MANIFEST_FILENAME = "__implicit_checkpoint__.json"
_MF_FILE_PREFIX = "__mf_"

# Sentinel for distinguishing "no default supplied" from default=None
MISSING = object()


def _pickle_serialize(obj: Any, name: str, directory: str) -> Dict:
    """Pickle fallback: write a single .bin blob, return new-format manifest entry."""
    protocol = pickle.HIGHEST_PROTOCOL
    data = pickle.dumps(obj, protocol=protocol)
    filename = _MF_FILE_PREFIX + name + "_0.bin"
    with open(os.path.join(directory, filename), "wb") as f:
        f.write(data)
    return {
        "files": [filename],
        "metadata": {
            "obj_type": type(obj).__qualname__,
            "size": len(data),
            "encoding": "pickle-v%d" % protocol,
            "serializer_info": {},
        },
    }


def _serialize(obj: Any, name: str, directory: str) -> Dict:
    """Serialize obj to directory. Uses DA SerializerStore when available, else pickle."""
    try:
        from metaflow.datastore.artifacts.serializer import (
            SerializationFormat,
            SerializerStore,
        )

        for serializer in SerializerStore.get_ordered_serializers():
            if serializer.can_serialize(obj):
                blobs, metadata = serializer.serialize(obj, format=SerializationFormat.STORAGE)
                filenames = []
                for i, blob in enumerate(blobs):
                    filename = "%s%s_%d.bin" % (_MF_FILE_PREFIX, name, i)
                    with open(os.path.join(directory, filename), "wb") as f:
                        f.write(blob.data if hasattr(blob, "data") else blob)
                    filenames.append(filename)
                return {
                    "files": filenames,
                    "metadata": dict(metadata._asdict()),
                }
    except Exception:
        # DA unavailable or not yet installed — fall through to pickle
        pass

    try:
        return _pickle_serialize(obj, name, directory)
    except (pickle.PicklingError, TypeError, AttributeError) as e:
        raise TypeError(
            "Cannot serialize '%s' (type: %s): %s" % (name, type(obj).__name__, e)
        ) from e


def _deserialize(directory: str, entry: Dict) -> Any:
    """Deserialize an object from directory using a manifest entry."""
    blob_bytes = []
    for filename in entry["files"]:
        with open(os.path.join(directory, filename), "rb") as f:
            blob_bytes.append(f.read())

    metadata_dict = entry["metadata"]
    encoding = metadata_dict.get("encoding", "")

    if encoding.startswith("pickle-"):
        return pickle.loads(blob_bytes[0])

    try:
        from metaflow.datastore.artifacts.serializer import (
            SerializationMetadata,
            SerializerStore,
        )

        metadata = SerializationMetadata(**metadata_dict)
        for serializer in SerializerStore.get_ordered_serializers():
            if serializer.can_deserialize(metadata):
                return serializer.deserialize(blob_bytes, metadata)
    except ImportError:
        pass

    # DA unavailable or no serializer claimed it — fall back to pickle
    return pickle.loads(blob_bytes[0])


def _normalize_entry(entry: Dict) -> Dict:
    """Normalize a pre-DA manifest entry to the new {"files", "metadata"} shape."""
    if "files" in entry:
        return entry
    # Old format: {"file": "...", "serializer": "pickle", "obj_type": "..."}
    filename = entry["file"]
    return {
        "files": [filename],
        "metadata": {
            "obj_type": entry.get("obj_type", ""),
            "size": 0,
            "encoding": "pickle-v%d" % pickle.HIGHEST_PROTOCOL,
            "serializer_info": {},
        },
    }


def _read_manifest(directory: str) -> Dict:
    """Read manifest file; returns empty dict if absent or malformed."""
    manifest_path = os.path.join(directory, MANIFEST_FILENAME)
    if not os.path.exists(manifest_path):
        return {}
    try:
        with open(manifest_path, "r") as f:
            raw = json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}
    return {k: _normalize_entry(v) for k, v in raw.items()}


def _write_manifest(directory: str, manifest: Dict) -> None:
    """Write manifest atomically via temp file + os.replace (POSIX atomic rename)."""
    manifest_path = os.path.join(directory, MANIFEST_FILENAME)
    tmp_fd, tmp_path = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(tmp_fd, "w") as f:
            json.dump(manifest, f, indent=2)
        os.replace(tmp_path, manifest_path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _is_rank_zero() -> bool:
    """In @parallel steps, only rank-0 (the control task) should write. Elsewhere, always True."""
    try:
        from metaflow import current

        if getattr(current, "parallel", None) is not None:
            return getattr(current.parallel, "node_index", 0) == 0
    except Exception:
        pass
    return True


def _next_generation(manifest: Dict) -> int:
    """Next monotonic generation number, derived from the manifest itself (no separate counter)."""
    max_gen = 0
    for entry in manifest.values():
        gen = entry.get("metadata", {}).get("generation", 0)
        if gen > max_gen:
            max_gen = gen
    return max_gen + 1


class SnapshotTransaction:
    """
    A commit boundary for `current.artifact_checkpoint.snapshot()`.

    Names added via `.add()` are serialized into an isolated scratch directory and
    buffered in memory — nothing touches the real checkpoint directory or manifest yet.
    On a clean `with`-block exit, the buffered files/entries are moved into the real
    checkpoint directory, stamped with a new generation, and uploaded via the
    checkpointer's `save()`. On an exception inside the block, the scratch directory
    is discarded and nothing durable changes — the transaction never happened.

    Only covers artifacts added via `.add()`. Direct file writes into
    `current.artifact_checkpoint.directory` (e.g. framework checkpoint writers) are not
    staged by this transaction and are not rolled back if the block raises.
    """

    def __init__(self, checkpointer: "ArtifactCurrentCheckpointer", *names: str):
        self._checkpointer = checkpointer
        self._scratch_dir = tempfile.TemporaryDirectory(
            prefix="metaflow_checkpoint_txn_"
        )
        self._pending: Dict[str, Dict] = {}
        for name in names:
            self.add(name)

    def add(self, name: str) -> None:
        """
        Serializes `self.{name}` from the flow into this transaction's scratch space.
        Staged only — not visible to `restore()` or uploaded until the transaction commits.
        """
        if not _is_rank_zero():
            return
        obj = getattr(self._checkpointer._flow, name)
        self._pending[name] = _serialize(obj, name, self._scratch_dir.name)

    def __enter__(self) -> "SnapshotTransaction":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        try:
            if exc_type is None and self._pending:
                self._commit()
        finally:
            self._scratch_dir.cleanup()
        return False

    def _commit(self) -> None:
        directory = self._checkpointer.directory
        manifest = _read_manifest(directory)
        generation = _next_generation(manifest)
        for name, entry in self._pending.items():
            for filename in entry["files"]:
                shutil.move(
                    os.path.join(self._scratch_dir.name, filename),
                    os.path.join(directory, filename),
                )
            entry["metadata"]["generation"] = generation
            manifest[name] = entry
        _write_manifest(directory, manifest)
        self._checkpointer.save()


class ArtifactCurrentCheckpointer:
    """
    Extends CurrentCheckpointer with artifact-based snapshot/restore methods.

    Only available when a step is decorated with `@artifact_checkpoint`.
    Accessed via `current.artifact_checkpoint` — the artifact methods are not present
    on the base `CurrentCheckpointer` returned by `@checkpoint`.
    """

    def snapshot(self, *names: str) -> SnapshotTransaction:
        """
        Opens a snapshot transaction — the commit boundary for artifact snapshots.

        Artifacts are only persisted (serialized + uploaded) if the `with` block
        exits cleanly; an exception inside the block leaves everything durable
        untouched.

        Usage
        -----
        with current.artifact_checkpoint.snapshot() as txn:
            txn.add("weights")
            txn.add("epoch")

        # shorthand when the names are known up front:
        with current.artifact_checkpoint.snapshot("weights", "epoch"):
            pass
        """
        return SnapshotTransaction(self, *names)

    def restore(
        self,
        name: str,
        *,
        default=None,
        default_factory: Optional[Callable] = None,
    ):
        """
        Reads the named attribute from the checkpoint manifest and returns its value.

        Behavior:
        - Checkpoint loaded + `name` in manifest  → return deserialized value
        - Checkpoint loaded + `name` absent        → return default / call default_factory()
        - No checkpoint loaded                     → return default / call default_factory()

        Parameters
        ----------
        name : str
            The attribute name to restore.
        default :
            Eagerly-evaluated fallback. Use for cheap scalars (0, None, "").
            Defaults to None. Cannot be combined with `default_factory`.
        default_factory : Callable, optional
            Zero-argument callable evaluated lazily only when the default is needed.
            Use for expensive objects. Cannot be combined with `default`.
        """
        if default_factory is not None and default is not None:
            raise CheckpointException(
                "restore('%s'): provide either 'default' or 'default_factory', not both"
                % name
            )

        def _resolve_default():
            if default_factory is not None:
                return default_factory()
            return default

        if not self.is_loaded:
            return _resolve_default()

        manifest = _read_manifest(self.directory)
        if not manifest:
            raise CheckpointException(
                "Checkpoint has no implicit manifest. "
                "If the previous attempt used the file-based API, use load_policy='none' "
                "and migrate manually via current.artifact_checkpoint.directory."
            )

        if name not in manifest:
            return _resolve_default()

        return _deserialize(self.directory, manifest[name])

    def freshness(self, name: str) -> Dict[str, Optional[Any]]:
        """
        Reports how up to date `name`'s manifest entry is relative to the most
        recently committed snapshot transaction in this checkpoint.

        The checkpoint directory is seeded from the previous attempt's checkpoint at
        task start and only ever grows — an artifact whose writing code path is
        skipped this attempt (or this iteration) silently keeps its old value. Use
        this to detect that instead of assuming co-written artifacts are in sync.

        Unlike `restore()`, this reads the manifest directly rather than gating on
        `is_loaded` — `is_loaded` only reflects whether a checkpoint was loaded from
        a *previous* attempt at task start, but transactions committed so far in the
        *current* attempt already update the on-disk manifest and are exactly what
        this is meant to detect skew across.

        Returns
        -------
        Dict with:
            "generation": the generation `name` was last committed in, or None if
                `name` has never been snapshotted.
            "is_current": True if `name` was part of the most recently committed
                transaction in this checkpoint; False if some other artifact has been
                committed more recently; None if `name` was never snapshotted.
        """
        manifest = _read_manifest(self.directory)
        if name not in manifest:
            return {"generation": None, "is_current": None}

        generation = manifest[name].get("metadata", {}).get("generation", 0)
        max_generation = max(
            (e.get("metadata", {}).get("generation", 0) for e in manifest.values()),
            default=0,
        )
        return {"generation": generation, "is_current": generation == max_generation}
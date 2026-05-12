"""
Manifest management, serialization, and the ArtifactCurrentCheckpointer for
artifact-based (implicit) checkpointing.

Artifacts are serialized to `current.checkpoint.directory` using the `__mf_` prefix
to avoid collisions with user-written files, and tracked via an atomic JSON manifest.
"""

import json
import os
import pickle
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


class ArtifactCurrentCheckpointer:
    """
    Extends CurrentCheckpointer with artifact-based snapshot/restore methods.

    Only available when a step is decorated with `@artifact_checkpoint`.
    Accessed via `current.checkpoint` — the artifact methods are not present
    on the base `CurrentCheckpointer` returned by `@checkpoint`.
    """

    def snapshot_artifact(self, name: str) -> None:
        """
        Serializes `self.{name}` to `current.checkpoint.directory` and updates the manifest.

        In `@parallel` steps only rank-0 writes; all other workers silently return.

        Parameters
        ----------
        name : str
            The name of the flow attribute to serialize.
        """
        from metaflow import current

        try:
            if getattr(current, "parallel", None) is not None:
                if getattr(current.parallel, "node_index", 0) != 0:
                    return
        except Exception:
            pass

        obj = getattr(self._flow, name)
        manifest = _read_manifest(self.directory)
        manifest[name] = _serialize(obj, name, self.directory)
        _write_manifest(self.directory, manifest)

    def restore_artifact(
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
                "restore_artifact('%s'): provide either 'default' or 'default_factory', not both"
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
                "and migrate manually via current.checkpoint.directory."
            )

        if name not in manifest:
            return _resolve_default()

        return _deserialize(self.directory, manifest[name])
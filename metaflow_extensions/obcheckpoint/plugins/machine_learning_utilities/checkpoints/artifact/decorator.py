"""
@artifact_checkpoint — a CheckpointDecorator subclass that sets up an
ArtifactCurrentCheckpointer as `current.artifact_checkpoint`, exposing
`snapshot` (a transaction context manager) / `restore` exclusively on steps
that opt in.

Usage::

    from metaflow_extensions.obcheckpoint import artifact_checkpoint

    @artifact_checkpoint(policy="fresh")
    @step
    def train(self):
        self.epoch = current.artifact_checkpoint.restore("epoch", default=0)
        ...
        with current.artifact_checkpoint.snapshot() as txn:
            txn.add("epoch")
"""

from ..decorator import CheckpointDecorator, CurrentCheckpointer
from .checkpointing import ArtifactCurrentCheckpointer
from ..exceptions import CheckpointException

_VALID_POLICIES = ("fresh",)


class _ArtifactCurrentCheckpointer(ArtifactCurrentCheckpointer, CurrentCheckpointer):
    """CurrentCheckpointer with artifact snapshot/restore mixed in."""


class ArtifactCheckpointDecorator(CheckpointDecorator):
    """
    Enables artifact-based (implicit) checkpointing for a step.

    Exposes `current.artifact_checkpoint` — a distinct object from
    `current.checkpoint` — with `snapshot`/`restore`/`freshness` in addition to
    the standard file-based API (`save`/`load`/`list`/`directory`/`is_loaded`).
    A step cannot be decorated with both `@checkpoint` and `@artifact_checkpoint`.

    Parameters
    ----------
    policy : str, default "fresh"
        Load policy. Currently only "fresh" is supported — loads the most recent
        checkpoint from the current run on retry.

    MF Add To Current
    -----------------
    artifact_checkpoint -> metaflow_extensions.obcheckpoint.plugins.machine_learning_utilities.checkpoints.artifact.decorator._ArtifactCurrentCheckpointer
        The `@artifact_checkpoint` decorator makes artifact-based checkpointing
        available through `current.artifact_checkpoint`.

        `current.artifact_checkpoint.snapshot()` returns a transaction context
        manager — artifacts added via `.add(name)` inside the `with` block are only
        serialized and uploaded if the block exits cleanly. `current.artifact_checkpoint.restore(name, default=..., default_factory=...)`
        reads a previously-snapshotted artifact back, falling back to the given
        default on cold start or if `name` was never snapshotted.
        `current.artifact_checkpoint.freshness(name)` reports whether `name` was
        part of the most recently committed transaction, to detect artifacts whose
        writing code path was skipped on a later attempt or iteration.

        You can also check `current.artifact_checkpoint.is_loaded`, inspect
        `current.artifact_checkpoint.info`, and use `current.artifact_checkpoint.directory`
        exactly as with `current.checkpoint`.

        @@ Returns
        ----------
        _ArtifactCurrentCheckpointer
            The object for handling artifact-based checkpointing within a step.
    """

    name = "artifact_checkpoint"

    defaults = {
        "policy": "fresh",
        # load_policy=None so the parent step_init validation check is a no-op;
        # the actual value is derived from `policy` in _resolve_settings.
        "load_policy": None,
        "temp_dir_root": None,
    }

    def _resolve_settings(self):
        return {
            "load_policy": "fresh",
            "temp_dir_root": self.attributes.get("temp_dir_root"),
        }

    def step_init_ctx(self, step_name):
        policy = self.attributes.get("policy", "fresh")
        if policy not in _VALID_POLICIES:
            raise CheckpointException(
                "@artifact_checkpoint: policy=%r is not supported. Valid policies: %s"
                % (policy, ", ".join(_VALID_POLICIES))
            )
        super().step_init_ctx(step_name)

    def _setup_checkpointer(
        self,
        flow,
        default_task_identifier,
        resolved_scope,
        load_policy,
        gang_scheduled_task=False,
        temp_dir_root=None,
    ):
        self._chkptr = _ArtifactCurrentCheckpointer(
            flow=flow,
            task_identifier=default_task_identifier,
            resolved_scope=resolved_scope,
            logger=self._logger,
            gang_scheduled_task=gang_scheduled_task,
            temp_dir_root=temp_dir_root,
        )
        return self._chkptr._setup_task_first_load(load_policy, flow)

    def _setup_current(self):
        from metaflow import current

        current._update_env(
            {
                "artifact_checkpoint": self._chkptr,
            }
        )


artifact_checkpoint = ArtifactCheckpointDecorator

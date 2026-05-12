"""
@artifact_checkpoint — a CheckpointDecorator subclass that sets up an
ArtifactCurrentCheckpointer as `current.checkpoint`, exposing
`snapshot_artifact` / `restore_artifact` exclusively on steps that opt in.

Usage::

    from metaflow_extensions.obcheckpoint import artifact_checkpoint

    @artifact_checkpoint(policy="fresh")
    @step
    def train(self):
        self.epoch = current.checkpoint.restore_artifact("epoch", default=0)
        ...
        current.checkpoint.snapshot_artifact("epoch")
        current.checkpoint.save()
"""

from ..decorator import CheckpointDecorator, CurrentCheckpointer, merge_dicts_with_precedence
from .checkpointing import ArtifactCurrentCheckpointer
from ..exceptions import CheckpointException

_VALID_POLICIES = ("fresh", "none")


class _ArtifactCurrentCheckpointer(ArtifactCurrentCheckpointer, CurrentCheckpointer):
    """CurrentCheckpointer with artifact snapshot/restore mixed in."""


class ArtifactCheckpointDecorator(CheckpointDecorator):
    """
    Enables artifact-based (implicit) checkpointing for a step.

    Replaces `current.checkpoint` with an extended object that exposes
    `snapshot_artifact` and `restore_artifact` in addition to the standard
    file-based API. These methods are not available on steps decorated with
    plain `@checkpoint`.

    Parameters
    ----------
    policy : str, default "fresh"
        Load policy. Supported values:
        - "fresh" — loads the most recent checkpoint from the current run on retry.
        - "none"  — no automatic loading; use `current.checkpoint.directory` manually.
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
        policy = self.attributes.get("policy", "fresh")
        return merge_dicts_with_precedence(
            {"load_policy": "fresh"},
            {"load_policy": policy, "temp_dir_root": self.attributes.get("temp_dir_root")},
        )

    def step_init(self, flow, graph, step_name, decorators, environment, flow_datastore, logger):
        policy = self.attributes.get("policy", "fresh")
        if policy not in _VALID_POLICIES:
            raise CheckpointException(
                "@artifact_checkpoint: policy=%r is not supported. Valid policies: %s"
                % (policy, ", ".join(_VALID_POLICIES))
            )
        super().step_init(flow, graph, step_name, decorators, environment, flow_datastore, logger)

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


artifact_checkpoint = ArtifactCheckpointDecorator

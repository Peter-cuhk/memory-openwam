"""WAM policy facade: one obs→action entry point over the two executors.

``WAMPolicy`` is the seam between the server (which hands it preprocessed
observations) and the execution mechanism (which schedules engine calls):

- sync mode (default): :class:`SyncInferenceExecutor` — blocking
  buffer-and-replan with a bounded execution horizon.
- async mode: :class:`AsyncInferenceExecutor` — double-buffered background
  inference overlapping generation with execution.

The executor is chosen once at construction from the normalized async
config; per-step dispatch is plain delegation.
"""

from pathlib import Path

import numpy as np

from openwam.deploy.engine import BaseInferenceEngine
from openwam.deploy.executors import (
    AsyncInferenceExecutor,
    SyncInferenceExecutor,
    normalize_execution_config,
)


class WAMPolicy:
    """Unified policy facade over the sync / async execution mechanisms.

    Args:
        engine: Inference engine that generates action chunks.
        cfg: Root config, retained for policy-level consumers.
        execution_config: ExecutionConfig-like. ``inference_horizon`` applies
            to both modes; ``inference_delay_steps`` applies only to async.
    """

    def __init__(self, engine: BaseInferenceEngine, cfg, execution_config=None):
        self.cfg = cfg
        self.engine = engine

        self._execution_config = normalize_execution_config(execution_config)
        self._async = self._execution_config.enabled

        # Memory-OpenWAM: keep every real observation of the episode so the
        # engine can rebuild the memory prefix at each replan.
        self._memory_buffer = None
        arch = getattr(engine, "architecture", None)
        if arch is not None and getattr(arch, "memory_enabled", False):
            from openwam.deploy.memory_buffer import EpisodeMemoryBuffer

            dl_cfg = getattr(cfg, "dataloader", None)
            video_stride = int(getattr(dl_cfg, "video_stride", 4) or 4) if dl_cfg is not None else 4
            self._memory_buffer = EpisodeMemoryBuffer(
                video_stride=video_stride, max_latents=int(arch.memory_cfg.max_latents)
            )
            if self._async:
                raise NotImplementedError("Memory-OpenWAM deploy currently supports the sync executor only.")
        if self._async:
            self._executor = AsyncInferenceExecutor(
                engine=engine,
                inference_horizon=self._execution_config.inference_horizon,
                inference_delay_steps=self._execution_config.inference_delay_steps,
            )
        else:
            self._executor = SyncInferenceExecutor(
                engine=engine,
                inference_horizon=self._execution_config.inference_horizon,
            )

    def predict_action(self, obs: dict) -> np.ndarray:
        """Return the next action for the given (already preprocessed) observation.

        The final legality projection for two-point command dims
        (``architecture.binary_command_dims``, from the CKPT's dataloader.binary_action_dims) runs
        HERE — after all executor arithmetic. The normalizer already emits exact ±1 for those dims,
        and this final boundary also protects engines or checkpoints that emit
        values between the two legal commands. Threshold 0.5 preserves the
        downstream command contract for the WS server and direct consumers.
        """
        if self._memory_buffer is not None:
            img = obs.get("image")
            if img is None:
                raise ValueError("Memory-OpenWAM requires obs['image'] at every control step.")
            self._memory_buffer.observe(img)
        action = self._executor.predict_action(self._build_conditions(obs))
        dims = getattr(getattr(self.engine, "architecture", None), "binary_command_dims", ()) or ()
        if dims:
            action = np.array(action)
            for d in dims:
                if d >= action.shape[-1]:
                    raise ValueError(
                        f"binary_command_dims includes {d} but the action is {action.shape[-1]}-D; "
                        "the ckpt config and the served action width disagree."
                    )
                action[..., d] = np.where(action[..., d] > 0.5, 1.0, -1.0)
        return action

    def reset(self, memory_context: dict | None = None, seed: int | None = None):
        """Clear executor state between episodes.

        ``memory_context`` (cross-episode memory, LIBERO-xep): earlier episodes to inject as memory for
        the episode that starts now, ``{"cache_dir": <xep cache>, "gap": 2, "episodes": [{"key":
        "fail/spatial/000472", "step": 180 (takeover prefix, optional), "select": "tail"|"uniform",
        "budget": 8}, ...]}`` (oldest first). Slots are chosen with the training reader's own rules
        (``openwam/dataloader/libero_xep.py``). ``seed`` makes each request's sampling noise
        ``seed + request index`` instead of the engine's fixed default.
        """
        self._executor.reset()
        if self._memory_buffer is not None:
            self._memory_buffer.reset()
        self._xep_context = self._load_xep_context(memory_context) if memory_context else None
        self._xep_gap = int((memory_context or {}).get("gap", 2))
        self._seed = None if seed is None else int(seed)
        self._n_requests = 0

    @staticmethod
    def _load_xep_context(memory_context: dict) -> list:
        import torch

        from openwam.dataloader.libero_xep import LATENT_STEPS, select_latents

        cache = Path(memory_context["cache_dir"])
        out = []
        for ep in memory_context.get("episodes", []):
            payload = torch.load(cache / "lat" / (str(ep["key"]).replace("/", "_") + ".pt"), map_location="cpu", weights_only=True)
            mem = payload["mem"]
            n = int(mem.shape[1])
            if ep.get("step") is not None:
                n = min((int(ep["step"]) + 1) // LATENT_STEPS + 1, n)
            sel = select_latents(n, int(ep.get("budget", 8)), str(ep.get("select", "tail" if ep.get("step") is not None else "uniform")))
            out.append((mem, sel))
        return out

    def shutdown(self):
        """Release executor resources (background threads in async mode)."""
        self._executor.shutdown()

    def _build_conditions(self, obs: dict) -> dict:
        """Assemble inference conditions from the current observation.

        Populates the engine-facing fields (``first_frame_image``,
        ``prompt``) from the server-preprocessed observation so the
        pipeline receives images without any further client-side work.
        """
        conditions = {
            "observation": obs,
        }
        img = obs.get("image")
        if img is not None:
            # Single first frame — pipeline expects list[PIL.Image]
            conditions["first_frame_image"] = [img]
        if obs.get("prompt"):
            conditions["prompt"] = obs["prompt"]
        if "state" in obs and obs["state"] is not None:
            conditions["proprio"] = obs["state"]
        if self._memory_buffer is not None:
            # Snapshot at replan time; the executor only calls generate when
            # its action buffer is empty, and the engine encodes the frames.
            conditions.update(self._memory_buffer.snapshot())
            if getattr(self, "_xep_context", None):
                conditions["memory_xep_context"] = self._xep_context
                conditions["memory_xep_gap"] = self._xep_gap
        if getattr(self, "_seed", None) is not None:
            conditions["seed"] = self._seed + self._n_requests
            self._n_requests += 1
        return conditions

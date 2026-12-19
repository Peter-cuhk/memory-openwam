"""Deploy-side episode memory buffer: cadence and alignment with the training layout."""

from openwam.deploy.memory_buffer import EpisodeMemoryBuffer, memory_times_for


def test_buffer_matches_training_layout_on_chunk_boundaries():
    buf = EpisodeMemoryBuffer(video_stride=4, max_latents=40)
    for t in range(16 * 3 + 1):  # control steps 0..48
        buf.observe(("frame", t))
        if t % 16 == 0:
            snap = buf.snapshot()
            c = t // 16
            assert snap["memory_context_index"] == c
            assert len(snap["memory_video"]) == 4 * c + 1
            assert snap["memory_video"][0] == ("frame", 0)
            assert snap["memory_video"][-1] == ("frame", t)
            assert snap["memory_times"] == list(range(c + 1))


def test_buffer_truncates_like_the_reader():
    assert memory_times_for(3, 40) == [0, 1, 2, 3]
    assert memory_times_for(10, 4) == [0, 8, 9, 10]
    buf = EpisodeMemoryBuffer(video_stride=4, max_latents=4)
    for t in range(16 * 10 + 1):
        buf.observe(t)
    snap = buf.snapshot()
    assert snap["memory_context_index"] == 10
    assert snap["memory_times"] == [0, 8, 9, 10]
    assert len(snap["memory_video"]) == 41  # full contiguous history; slots selected after encoding


def test_buffer_off_boundary_uses_last_complete_chunk_and_reset():
    buf = EpisodeMemoryBuffer(video_stride=4, max_latents=40)
    for t in range(23):
        buf.observe(t)
    snap = buf.snapshot()  # 6 kept frames (0,4,..,20) -> c = 1, frames 0..16
    assert snap["memory_context_index"] == 1
    assert snap["memory_video"] == [0, 4, 8, 12, 16]
    buf.reset()
    buf.observe(0)
    snap = buf.snapshot()
    assert snap["memory_context_index"] == 0 and snap["memory_video"] == [0] and snap["memory_times"] == [0]


def test_policy_snapshots_memory_only_at_replans(caplog):
    """WAMPolicy + sync executor (horizon 16, stride 4): the engine sees memory only at steps 0/16/32,
    with c = 0/1/2 (1 latent = 16 steps) and s_{4c} = the current frame; no chunk-boundary warning on the steps in between."""
    import logging
    from types import SimpleNamespace

    import numpy as np

    from openwam.deploy.policy import WAMPolicy

    class FakeEngine:
        def __init__(self):
            self.architecture = SimpleNamespace(memory_enabled=True, memory_cfg=SimpleNamespace(max_latents=64))
            self.calls = []

        def generate(self, conditions):
            self.calls.append(conditions)
            return {"actions": np.zeros((32, 3), np.float32)}

    engine = FakeEngine()
    cfg = SimpleNamespace(dataloader=SimpleNamespace(video_stride=4))
    policy = WAMPolicy(engine, cfg, {"mode": "sync", "inference_horizon": 16})
    with caplog.at_level(logging.WARNING):
        for t in range(40):
            policy.predict_action({"image": f"frame{t}", "prompt": "p"})
    assert [c["memory_context_index"] for c in engine.calls] == [0, 1, 2]
    for c, t in zip(engine.calls, (0, 16, 32)):
        assert c["memory_video"][-1] == f"frame{t}" == c["first_frame_image"][0]
        assert len(c["memory_video"]) == t // 4 + 1
    assert not [r for r in caplog.records if "chunk boundary" in r.getMessage()]

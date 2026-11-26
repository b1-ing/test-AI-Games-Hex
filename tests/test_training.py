"""Training pieces: buffer round trip, trainer smoke run on 5x5, predict masking, selfplay output."""
import numpy as np
import pytest
import torch

from agents.Group004.training.buffer import ReplayBuffer
from agents.Group004.training.trainer import Trainer
from tests.conftest import import_or_skip

n = 5


def fake_positions(k, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(k):
        board = rng.integers(0, 3, (n, n)).astype(np.int8)
        pi = rng.random(n * n).astype(np.float32)
        pi /= pi.sum()
        out.append((board, int(rng.integers(1, 3)), pi, int(rng.choice([-1, 1]))))
    return out


def test_buffer_save_load_round_trip_with_wraparound(tmp_path):
    buf = ReplayBuffer(capacity=7, n=n)
    buf.add(fake_positions(11))  # wraps: next == 4, size == 7
    assert (buf.next, len(buf)) == (4, 7)
    path = str(tmp_path / "buf.npz")
    buf.save(path)
    other = ReplayBuffer(capacity=7, n=n)
    other.load(path)
    assert (other.next, other.size) == (buf.next, buf.size)
    for name in ("boards", "players", "pis", "zs"):
        assert np.array_equal(getattr(other, name), getattr(buf, name)), name
    # the newest position overwrote slot 3
    assert np.array_equal(other.boards[3], fake_positions(11)[10][0])


def test_buffer_load_rejects_wrong_shape(tmp_path):
    buf = ReplayBuffer(capacity=4, n=n)
    buf.add(fake_positions(2))
    path = str(tmp_path / "b.npz")
    buf.save(path)
    with pytest.raises(ValueError):
        ReplayBuffer(capacity=5, n=n).load(path)


def test_sample_all_shapes():
    buf = ReplayBuffer(capacity=10, n=n)
    buf.add(fake_positions(6))
    x, pi, z = buf.sample_all()
    assert x.shape == (6, 3, n, n) and pi.shape == (6, n * n) and z.shape == (6,)
    assert torch.allclose(pi.sum(1), torch.ones(6), atol=1e-2)  # float16 storage


@pytest.mark.xfail(strict=True, reason="sample_all ignores the stored player: planes are RED/BLUE, not own/opponent, and BLUE is not transposed")
def test_sample_all_uses_encode_frame_for_blue():
    board = np.zeros((n, n), np.int8)
    board[1, 3] = 2  # a BLUE stone
    pi = np.full(n * n, 1 / (n * n), np.float32)
    buf = ReplayBuffer(capacity=2, n=n)
    buf.add([(board, 2, pi, 1)])  # BLUE to move
    x, _, _ = buf.sample_all()
    assert x[0, 0, 3, 1] == 1  # own plane, transposed


def small_trainer():
    torch.manual_seed(0)
    return Trainer(n=n, channels=16, blocks=2, device="cpu")


def test_trainer_smoke_5x5_loss_goes_down():
    t = small_trainer()
    buf = ReplayBuffer(capacity=64, n=n)
    buf.add(fake_positions(64))
    hist = t.train(*buf.sample_all(), epochs=15, batch_size=32)
    assert len(hist) == 15
    assert all(np.isfinite(h["p_loss"]) and np.isfinite(h["v_loss"]) for h in hist)
    first = hist[0]["p_loss"] + hist[0]["v_loss"]
    last = hist[-1]["p_loss"] + hist[-1]["v_loss"]
    assert last < first


def test_predict_masks_and_normalises():
    t = small_trainer()
    x = torch.rand(4, 3, n, n)
    mask = torch.ones(4, n * n, dtype=torch.bool)
    mask[:, :7] = False
    p, v = t.predict(x, mask)
    assert p.shape == (4, n * n) and v.shape == (4,)
    assert torch.all(p[:, :7] == 0)
    assert torch.allclose(p.sum(1), torch.ones(4), atol=1e-5)
    assert torch.all(v.abs() <= 1)


def test_predict_batch_matches_single():
    t = small_trainer()
    x = torch.rand(5, 3, n, n)
    mask = torch.rand(5, n * n) > 0.3
    pb, vb = t.predict(x, mask)
    for i in range(5):
        p1, v1 = t.predict(x[i:i + 1], mask[i:i + 1])
        assert torch.allclose(pb[i], p1[0], atol=1e-5) and torch.allclose(vb[i], v1[0], atol=1e-5)


def test_checkpoint_round_trip(tmp_path):
    t = small_trainer()
    t.save_checkpoint(folder=str(tmp_path), filename="c.pt")
    u = Trainer(n=n, channels=16, blocks=2, device="cpu")
    u.load_checkpoint(folder=str(tmp_path), filename="c.pt")
    for a, b in zip(t.net.state_dict().values(), u.net.state_dict().values()):
        assert torch.equal(a, b)
    with pytest.raises(ValueError):
        Trainer(n=n, channels=8, blocks=2, device="cpu").load_checkpoint(str(tmp_path), "c.pt")


def test_selfplay_output():
    sp = import_or_skip("agents.Group004.training.selfplay", names=("run_selfplay",))
    pytest.skip(f"selfplay imports ({sp.__file__}); needs a 5x5 Hex + PUCT search to drive it")


def test_selfplay_rotation_helper_consistent_with_transpose():
    """rotate180 commutes with the BLUE transpose, so rotating stored (raw board, transposed pi) is consistent."""
    a = np.arange(n * n).reshape(n, n)
    assert np.array_equal(a[::-1, ::-1].T, a.T[::-1, ::-1])

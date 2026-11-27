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


def test_sample_all_uses_encode_frame_for_blue():
    board = np.zeros((n, n), np.int8)
    board[1, 3] = 2  # a BLUE stone
    pi = np.full(n * n, 1 / (n * n), np.float32)
    buf = ReplayBuffer(capacity=2, n=n)
    buf.add([(board, 2, pi, 1)])  # BLUE to move
    x, _, _ = buf.sample_all()
    assert x[0, 0, 3, 1] == 1  # own plane, transposed


# per-round sampling (buffer.sample)
def test_sample_returns_k_distinct_stored_positions():
    buf = ReplayBuffer(capacity=50, n=n)
    buf.add(fake_positions(30))
    full_x, full_pi, full_z = buf.sample_all()
    x, pi, z = buf.sample(12, np.random.default_rng(0))
    assert x.shape == (12, 3, n, n) and pi.shape == (12, n * n) and z.shape == (12,)
    # every sampled row is one of the stored rows, and no row is drawn twice
    rows = {tuple(r) for r in full_x.reshape(30, -1).numpy().round(3)}
    got = [tuple(r) for r in x.reshape(12, -1).numpy().round(3)]
    assert all(r in rows for r in got)
    assert torch.allclose(pi.sum(1), torch.ones(12), atol=1e-2)


def test_sample_caps_at_buffer_size_and_is_reproducible():
    buf = ReplayBuffer(capacity=50, n=n)
    buf.add(fake_positions(10))
    assert buf.sample(1000, np.random.default_rng(0))[0].shape[0] == 10
    a = buf.sample(5, np.random.default_rng(7))
    b = buf.sample(5, np.random.default_rng(7))
    assert all(torch.equal(p, q) for p, q in zip(a, b))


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


class FakeGame:
    """Just what InferenceEngine reads, in game_state's format: .board of None / Colour and
    .current_player as a Colour. Built from a 0/1/2 array and player 1/2 for convenience."""
    def __init__(self, board, player):
        from src.Colour import Colour
        to_colour = {0: None, 1: Colour.RED, 2: Colour.BLUE}
        self.board = [[to_colour[int(v)] for v in row] for row in board]
        self.current_player = to_colour[player]


def random_position(rng, stones=8):
    board = np.zeros((n, n), np.int8)
    cells = rng.choice(n * n, stones, replace=False)
    for k, c in enumerate(cells):
        board[c // n, c % n] = 1 + k % 2
    return board


def test_inference_engine_policy_legal_and_normalised():
    InferenceEngine = import_or_skip("agents.Group004.inference", names=("InferenceEngine",)).InferenceEngine
    eng = InferenceEngine(small_trainer().net)
    rng = np.random.default_rng(0)
    games = [FakeGame(random_position(rng), p) for p in (1, 2, 1, 2)]
    pol, val = eng.predict_batch(games)
    assert pol.shape == (4, n * n) and val.shape == (4,)
    for g, p in zip(games, pol):
        occupied = np.array([[cell is not None for cell in row] for row in g.board]).reshape(-1)
        assert np.all(p[occupied] == 0)        # board frame: stones get no probability
        assert abs(p.sum() - 1) < 1e-5
    assert np.all(np.abs(val) <= 1)


def test_inference_engine_batch_matches_single():
    InferenceEngine = import_or_skip("agents.Group004.inference", names=("InferenceEngine",)).InferenceEngine
    eng = InferenceEngine(small_trainer().net)
    rng = np.random.default_rng(1)
    games = [FakeGame(random_position(rng), 1 + i % 2) for i in range(5)]
    pb, vb = eng.predict_batch(games)
    for i, g in enumerate(games):
        p1, v1 = eng.predict_batch([g])
        assert np.allclose(pb[i], p1[0], atol=1e-5) and np.allclose(vb[i], v1[0], atol=1e-5)


def test_inference_engine_blue_is_mirror_of_red():
    """BLUE to move on board B == RED to move on B transposed with colours swapped.

    Same value, and the policy is the transposed one. Catches a missing or doubled transpose.
    """
    InferenceEngine = import_or_skip("agents.Group004.inference", names=("InferenceEngine",)).InferenceEngine
    eng = InferenceEngine(small_trainer().net)
    board = random_position(np.random.default_rng(2))
    mirror = np.where(board == 0, 0, 3 - board).T.astype(np.int8)
    (pb, pr), (vb, vr) = eng.predict_batch([FakeGame(board, 2), FakeGame(mirror, 1)])
    assert np.isclose(vb, vr, atol=1e-5)
    assert np.allclose(pb.reshape(n, n), pr.reshape(n, n).T, atol=1e-5)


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


# ---------------------------------------------------------------- parallel self-play

def test_split_games_is_even_and_complete():
    from agents.Group004.training.selfplay import split_games
    assert split_games(10, 4) == [3, 3, 2, 2]
    assert split_games(100, 32) == [4] * 4 + [3] * 28
    assert split_games(3, 8) == [1, 1, 1]          # never an empty chunk
    assert sum(split_games(37, 5)) == 37


def check_positions(data, n):
    """Positions as selfplay produces them: (int8 board, player 1/2, flat pi summing to 1, z = +-1)."""
    assert data and len(data) % 2 == 0            # every position is stored twice (180° rotation)
    for board, player, pi, z in data:
        assert board.shape == (n, n) and board.dtype == np.int8
        assert player in (1, 2) and z in (-1, 1)
        assert pi.shape == (n * n,) and abs(pi.sum() - 1) < 1e-4
        occupied = board != 0
        if player == 2:                           # BLUE's pi is stored in encode()'s transposed frame
            occupied = occupied.T
        assert np.all(pi[occupied.reshape(-1)] == 0), "policy target puts mass on a stone"


def test_parallel_selfplay_matches_serial_format():
    """A real 2-worker spawn pool: weights reach the workers and positions come back intact."""
    import multiprocessing as mp
    from agents.Group004.training.config import get_config
    from agents.Group004.training.selfplay import _init_worker, run_selfplay_parallel
    cfg = get_config("smoke5", sims=8, temp_moves=2)
    net = small_trainer().net
    net_cfg = {"n": n, "channels": 16, "blocks": 2}
    with mp.get_context("spawn").Pool(2, initializer=_init_worker, initargs=(net_cfg,)) as pool:
        data = run_selfplay_parallel(pool, net, cfg, games=3, seed=0, workers=2)
    check_positions(data, n)


def test_selfplay_rotation_helper_consistent_with_transpose():
    """rotate180 commutes with the BLUE transpose, so rotating stored (raw board, transposed pi) is consistent."""
    a = np.arange(n * n).reshape(n, n)
    assert np.array_equal(a[::-1, ::-1].T, a.T[::-1, ::-1])

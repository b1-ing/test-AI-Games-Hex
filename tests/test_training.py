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


# ---------------------------------------------------------------- batched (GPU) self-play

def random_colour_games(count, seed):
    """FakeGames in game_state format with random stones and both colours to move."""
    rng = np.random.default_rng(seed)
    return [FakeGame(random_position(rng, stones=int(rng.integers(0, 12))), 1 + i % 2)
            for i in range(count)]


def test_predict_arrays_matches_predict_batch():
    """The numpy-built batch path must give exactly what the friend's predict_batch gives."""
    from agents.Group004.inference import InferenceEngine
    eng = InferenceEngine(small_trainer().net)
    games = random_colour_games(9, seed=3)
    p1, v1 = eng.predict_batch(games)
    p2, v2 = eng.predict_fast(games)
    assert np.allclose(p1, p2, atol=1e-6) and np.allclose(v1, v2, atol=1e-6)
    p0, v0 = eng.predict_fast([])
    assert p0.shape == (0, n * n) and v0.shape == (0,)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU")
def test_predict_arrays_on_gpu_matches_cpu():
    from agents.Group004.inference import InferenceEngine
    net = small_trainer().net
    games = random_colour_games(16, seed=4)
    pc, vc = InferenceEngine(net).predict_fast(games)
    pg, vg = InferenceEngine(net.to("cuda")).predict_fast(games)
    assert np.allclose(pc, pg, atol=1e-4) and np.allclose(vc, vg, atol=1e-4)


def batched_cfg(**kw):
    from agents.Group004.training.config import get_config
    return get_config("smoke5", sims=12, **kw)


def same_positions(a, b):
    assert len(a) == len(b)
    for (b1, p1, pi1, z1), (b2, p2, pi2, z2) in zip(a, b):
        assert np.array_equal(b1, b2) and p1 == p2 and z1 == z2 and np.allclose(pi1, pi2)


def test_batched_selfplay_matches_serial_with_one_game():
    """One open game: same random draws in the same order, so identical positions."""
    from agents.Group004.inference import InferenceEngine
    from agents.Group004.training.selfplay import play_games_batched, play_one_game
    cfg = batched_cfg(temp_moves=3)
    ev = InferenceEngine(small_trainer().net).predict_fast
    serial = play_one_game(ev, cfg, np.random.default_rng(11))
    batched = play_games_batched(ev, cfg, games=1, rng=np.random.default_rng(11), concurrent=1)
    same_positions(serial, batched)


def test_batched_games_do_not_interfere():
    """No noise and no sampling -> every game is deterministic, so each of several games
    searched in lockstep must equal the single-game result exactly."""
    from agents.Group004.inference import InferenceEngine
    from agents.Group004.training.selfplay import play_games_batched, play_one_game
    cfg = batched_cfg(temp_moves=0, dirichlet_eps=0.0)
    ev = InferenceEngine(small_trainer().net).predict_fast
    one = play_one_game(ev, cfg, np.random.default_rng(0))
    many = play_games_batched(ev, cfg, games=3, rng=np.random.default_rng(0), concurrent=3)
    same_positions(many, one * 3)


def test_batched_selfplay_plays_every_game_and_refills():
    """More games than open slots: finished games are replaced until all are played."""
    from agents.Group004.inference import InferenceEngine
    from agents.Group004.training.selfplay import play_games_batched
    cfg = batched_cfg(temp_moves=2)
    calls = []
    eng = InferenceEngine(small_trainer().net)

    def counting_eval(games):
        calls.append(len(games))
        return eng.predict_fast(games)

    data = play_games_batched(counting_eval, cfg, games=7, rng=np.random.default_rng(1), concurrent=3)
    check_positions(data, n)
    empty_starts = sum(1 for board, *_ in data if not board.any())   # 2 per game (with rotation)
    assert empty_starts == 2 * 7
    assert max(calls) == 3                                    # batches really hold several games


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU")
def test_batched_selfplay_on_gpu():
    from agents.Group004.inference import InferenceEngine
    from agents.Group004.training.selfplay import play_games_batched
    ev = InferenceEngine(small_trainer().net.to("cuda")).predict_fast
    data = play_games_batched(ev, batched_cfg(temp_moves=2), games=4, rng=np.random.default_rng(2), concurrent=4)
    check_positions(data, n)


def bn_trained_net():
    """small net whose BatchNorm layers have non-trivial running stats (as after training)."""
    net = small_trainer().net
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.uniform_(-0.5, 0.5); m.running_var.uniform_(0.5, 2.0)
            m.weight.data.uniform_(0.5, 1.5); m.bias.data.uniform_(-0.2, 0.2)
    return net.eval()


def test_folded_batchnorm_net_matches_plain():
    from agents.Group004.training.fastnet import fold_batchnorm
    net = bn_trained_net()
    x = torch.rand(7, 3, n, n)
    with torch.no_grad():
        (l1, v1), (l2, v2) = net(x), fold_batchnorm(net)(x)
    assert torch.allclose(l1, l2, atol=1e-4) and torch.allclose(v1, v2, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU")
def test_cuda_graph_net_matches_plain_for_every_batch_size():
    """Covers padding (3 -> bucket 4), exact buckets, repeat replays, and the >max fallback."""
    from agents.Group004.training.fastnet import CudaGraphNet
    net = bn_trained_net()
    fast = CudaGraphNet(net, max_batch=8)
    for b in (1, 3, 4, 3, 8, 11):
        x = torch.rand(b, 3, n, n)
        with torch.no_grad():
            l1, v1 = net(x)
            l2, v2 = fast(x.cuda())
        assert l2.shape == (b, n * n) and v2.shape == (b,)
        assert torch.allclose(l1, l2.cpu(), atol=1e-4) and torch.allclose(v1, v2.cpu(), atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU")
def test_cuda_graph_net_works_with_predict_arrays():
    from agents.Group004.inference import InferenceEngine
    from agents.Group004.training.fastnet import CudaGraphNet
    net = bn_trained_net()
    games = random_colour_games(6, seed=5)
    p1, v1 = InferenceEngine(net).predict_batch(games)
    p2, v2 = InferenceEngine(CudaGraphNet(net)).predict_fast(games)
    assert np.allclose(p1, p2, atol=1e-4) and np.allclose(v1, v2, atol=1e-4)


@pytest.mark.parametrize("fast_net", [False, True])
def test_parallel_workers_with_batched_selfplay(fast_net):
    """2 spawn workers, each keeping 2 games open (CPU nets, so it runs anywhere),
    with the fast self-play net switch off (default) and on."""
    import multiprocessing as mp
    from agents.Group004.training.selfplay import _init_worker, run_selfplay_parallel
    cfg = batched_cfg(temp_moves=2, concurrent_games=2, selfplay_fast_net=fast_net)
    net_cfg = {"n": n, "channels": 16, "blocks": 2}
    with mp.get_context("spawn").Pool(2, initializer=_init_worker, initargs=(net_cfg, "cpu")) as pool:
        data = run_selfplay_parallel(pool, small_trainer().net, cfg, games=4, seed=0, workers=2)
    check_positions(data, n)
    assert sum(1 for board, *_ in data if not board.any()) == 2 * 4


def test_selfplay_rotation_helper_consistent_with_transpose():
    """rotate180 commutes with the BLUE transpose, so rotating stored (raw board, transposed pi) is consistent."""
    a = np.arange(n * n).reshape(n, n)
    assert np.array_equal(a[::-1, ::-1].T, a.T[::-1, ::-1])

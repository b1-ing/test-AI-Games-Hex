"""Plain UCT baseline in mcts.py."""
import random

import pytest

from agents.Group004.game_state import Hex
from agents.Group004.mcts import mcts_search, legal_moves
from src.Colour import Colour


def test_returns_legal_move_on_empty_board():
    random.seed(0)
    g = Hex()
    move, root = mcts_search(g, iters=50)
    assert move in legal_moves(g)
    assert root.N == 50


def test_finds_immediate_win():
    """RED has column 0 except (5,0): the only sane move is (5,0). Checks value sign on backup."""
    random.seed(1)
    g = Hex()
    blue_cells = [(r, 10) for r in range(11)]
    for r in range(11):
        if r == 5:
            continue
        g.current_player = Colour.RED
        g.make_move((r, 0))
        g.current_player = Colour.BLUE
        g.make_move(blue_cells[r])
    g.current_player = Colour.RED
    move, _ = mcts_search(g, iters=1500)
    assert move == (5, 0)


def test_legal_moves_are_the_empty_cells():
    g = Hex()
    assert len(legal_moves(g)) == 121
    g.make_move((5, 5))
    moves = legal_moves(g)
    assert len(moves) == 120 and (5, 5) not in moves


def test_does_not_modify_root_state():
    g = Hex()
    g.make_move((5, 5))
    snap = [row[:] for row in g.board]
    mcts_search(g, iters=30)
    assert g.board == snap and g.number_of_moves == 1


@pytest.mark.xfail(strict=True, reason="best_move() calls max() on an empty children list for a finished position")
def test_finished_position_does_not_crash():
    g = Hex()
    for r in range(11):
        g.current_player = Colour.RED
        g.make_move((r, 0))
    assert g.winner is not None
    mcts_search(g, iters=10)


def test_puct_search_exists():
    from tests.conftest import import_or_skip
    import_or_skip("agents.Group004.mcts", names=("search", "advance"))


# ---------------------------------------------------------------- PUCT search

def uniform_evaluate(games):
    """Knows nothing: uniform policy, value 0. Only correct backups can find wins/blocks."""
    import numpy as np
    n = games[0].SIZE
    return np.full((len(games), n * n), 1.0 / (n * n), np.float32), np.zeros(len(games), np.float32)


def five_by_five_threats(to_move):
    """RED has column 0 except (2,0); BLUE has column 4 except (2,4). Either fills its gap to win."""
    g = Hex(5)
    for r in (0, 1, 3, 4):
        g.current_player = Colour.RED
        g.make_move((r, 0))
        g.current_player = Colour.BLUE
        g.make_move((r, 4))
    g.current_player = to_move
    return g


def test_puct_visits_are_legal_and_sum_to_sims():
    from agents.Group004.mcts import search
    g = Hex(5)
    g.make_move((2, 2))
    visits, root = search(g, uniform_evaluate, sims=60)
    assert sum(visits.values()) == 60
    assert all(m in legal_moves(g) for m in visits)
    assert root.N == 60
    assert g.number_of_moves == 1   # real game untouched


def test_puct_takes_immediate_win():
    from agents.Group004.mcts import search
    visits, _ = search(five_by_five_threats(Colour.RED), uniform_evaluate, sims=300)
    assert max(visits, key=visits.get) == (2, 0)


def test_puct_blocks_opponents_immediate_win():
    """BLUE to move, RED threatens (2,0): any other BLUE move loses at once (two-level sign check).
    BLUE also threatens (2,4), and winning beats blocking, so remove that threat first."""
    from agents.Group004.mcts import search
    g = Hex(5)
    for r in (0, 1, 3, 4):
        g.current_player = Colour.RED
        g.make_move((r, 0))
    g.current_player = Colour.BLUE
    for cell in ((0, 2), (4, 2), (0, 3)):
        g.make_move(cell)
        g.current_player = Colour.BLUE
    visits, _ = search(g, uniform_evaluate, sims=400)
    assert max(visits, key=visits.get) == (2, 0)


def test_puct_root_noise_does_not_compound_and_advance_reuses_tree():
    import numpy as np
    from agents.Group004.mcts import search, advance
    g = Hex(5)
    rng = np.random.default_rng(0)
    _, root = search(g, uniform_evaluate, sims=40, noise=True, rng=rng)
    base = {m: ch.base_prior for m, ch in root.children.items()}
    for _ in range(5):
        _, root = search(g, uniform_evaluate, sims=1, noise=True, root=root, rng=rng)
    assert all(abs(ch.base_prior - base[m]) < 1e-12 for m, ch in root.children.items())
    assert abs(sum(ch.prior for ch in root.children.values()) - 1) < 1e-6
    move = max(root.children, key=lambda m: root.children[m].N)
    sub = advance(root, move)
    assert sub is not None and sub.N == root.children[move].N
    assert advance(root, (-5, -5)) is None and advance(None, move) is None


def test_puct_finished_game_returns_no_visits():
    from agents.Group004.mcts import search
    g = Hex(5)
    for r in range(5):
        g.current_player = Colour.RED
        g.make_move((r, 0))
    assert search(g, uniform_evaluate, sims=10) == ({}, None)

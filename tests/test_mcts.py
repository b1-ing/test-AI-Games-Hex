"""Plain UCT baseline in mcts.py."""
import random

import pytest

from agents.Group004.game_state import Hex
from agents.Group004.mcts import mcts_search, legal_moves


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
        g.current_player = 1
        g.make_move((r, 0))
        g.current_player = 2
        g.make_move(blue_cells[r])
    g.current_player = 1
    move, _ = mcts_search(g, iters=1500)
    assert move == (5, 0)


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
        g.current_player = 1
        g.make_move((r, 0))
    assert g.winner is not None
    mcts_search(g, iters=10)


def test_puct_search_exists():
    from tests.conftest import import_or_skip
    import_or_skip("agents.Group004.mcts", names=("search", "advance"))

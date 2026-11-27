"""Game state: neighbours, win detection (DFS vs union-find vs bitboard), engine agreement, swap."""
import random
from collections import deque

import pytest

from agents.Group004.game_state import Hex
from src.Board import Board
from src.Colour import Colour
from src.Tile import Tile
from tests.conftest import import_or_skip, random_game_moves

N = Hex().SIZE  # default board size
CONTRACT_OFFSETS = {(-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0)}


def bfs_winner(board, n):
    """Reference win check, independent of both the engine and union-find.
    board[r][c] in {None, Colour.RED (top-bottom), Colour.BLUE (left-right)}."""
    for side in (Colour.RED, Colour.BLUE):
        starts = [(0, c) for c in range(n)] if side == Colour.RED else [(r, 0) for r in range(n)]
        seen, q = set(), deque(s for s in starts if board[s[0]][s[1]] == side)
        seen.update(q)
        while q:
            r, c = q.popleft()
            if (side == Colour.RED and r == n - 1) or (side == Colour.BLUE and c == n - 1):
                return side
            for dr, dc in CONTRACT_OFFSETS:
                nr, nc = r + dr, c + dc
                if 0 <= nr < n and 0 <= nc < n and (nr, nc) not in seen and board[nr][nc] == side:
                    seen.add((nr, nc))
                    q.append((nr, nc))
    return None


def test_engine_offsets_match_contract():
    engine = set(zip(Tile.I_DISPLACEMENTS, Tile.J_DISPLACEMENTS))
    assert engine == CONTRACT_OFFSETS


def test_game_state_offsets_match_contract():
    g = Hex()
    got = {(r - 5, c - 5) for r, c in g.get_neighbors((5, 5))}
    assert got == CONTRACT_OFFSETS


def test_corner_neighbours_in_bounds():
    g = Hex()
    assert set(g.get_neighbors((0, 0))) == {(0, 1), (1, 0)}
    assert set(g.get_neighbors((N - 1, N - 1))) == {(N - 1, N - 2), (N - 2, N - 1)}


@pytest.mark.parametrize("seed", range(200))
def test_union_find_matches_bfs_every_move(seed):
    rng = random.Random(seed)
    g = Hex()
    for cell in random_game_moves(N, rng):
        assert g.make_move(cell)
        ref = bfs_winner(g.board, N)
        assert g.winner == ref, f"seed {seed} after {g.number_of_moves} moves"
        if g.winner is not None:
            break
    assert g.winner is not None, "a full Hex board always has a winner"


def test_bitboard_matches_union_find():
    bb = import_or_skip("agents.Group004.bitboard")
    pytest.skip(f"bitboard exists ({bb.__file__}) but its API is not agreed yet; write this test against it")


@pytest.mark.parametrize("seed", range(100))
def test_engine_has_ended_agrees_every_move(seed):
    """Same random moves on engine Board and our Hex; has_ended must agree after every move."""
    rng = random.Random(1000 + seed)
    g, b = Hex(), Board(N)
    for cell in random_game_moves(N, rng):
        mover = g.current_player
        g.make_move(cell)
        b.set_tile_colour(cell[0], cell[1], mover)
        for col in (Colour.RED, Colour.BLUE):
            assert b.has_ended(col) == (g.winner == col), f"seed {seed}, {col} after {g.number_of_moves}"
        if g.winner is not None:
            break


def test_illegal_moves_rejected():
    g = Hex()
    assert g.make_move((0, 0))
    assert not g.make_move((0, 0))
    assert not g.make_move((-1, 0))
    assert not g.make_move((0, N))


def test_swap_changes_nothing_on_the_board():
    """In colours a swap is a no-op on the position (the engine swaps which AGENT is which
    colour): same stones, BLUE still to move, and swapping is no longer available."""
    g = Hex()
    g.make_move((3, 4))  # RED's opening stone
    assert g.swap_available and g.current_player == Colour.BLUE
    before = [row[:] for row in g.board]
    g.swap()
    assert g.board == before
    assert g.current_player == Colour.BLUE
    assert g.number_of_moves == 1
    assert not g.swap_available
    with pytest.raises(ValueError):
        g.swap()                      # only once
    g.make_move((5, 5))
    assert g.board[5][5] == Colour.BLUE


def test_swap_only_on_turn_two():
    g = Hex()
    with pytest.raises(ValueError):
        g.swap()
    g.make_move((0, 0))
    g.make_move((1, 1))
    with pytest.raises(ValueError):
        g.swap()


def test_clone_is_independent():
    g = Hex()
    g.make_move((0, 0))
    h = g.clone()
    h.make_move((1, 1))
    assert g.board[1][1] is None and g.number_of_moves == 1
    assert h.number_of_moves == 2


def test_new_game_is_empty_with_red_to_move():
    g = Hex()
    assert all(cell is None for row in g.board for cell in row)
    assert g.current_player == Colour.RED and g.winner is None and not g.swap_available


def test_win_is_reported_as_a_colour_and_turn_stays_with_winner():
    """mcts.expand reads current_player before make_move and relies on it not switching on a win."""
    g = Hex()
    for r in range(N):
        g.current_player = Colour.RED
        g.make_move((r, 0))
    assert g.winner == Colour.RED
    assert g.current_player == Colour.RED


def test_board_size_configurable():
    g = Hex(5)
    assert g.SIZE == 5
    assert len(g.board) == 5 and all(len(row) == 5 for row in g.board)
    assert not g.make_move((0, 5))  # off a 5x5 board
    assert Hex().SIZE == 11         # default unchanged


def test_clone_keeps_size():
    g = Hex(5)
    g.make_move((2, 2))
    h = g.clone()
    assert h.SIZE == 5
    assert h.board == g.board


@pytest.mark.parametrize("seed", range(100))
def test_union_find_matches_bfs_5x5(seed):
    """Same check as the 11x11 one, on the 5x5 board the smoke test trains on."""
    rng = random.Random(5000 + seed)
    g = Hex(5)
    for cell in random_game_moves(5, rng):
        assert g.make_move(cell)
        ref = bfs_winner(g.board, 5)
        assert g.winner == ref, f"seed {seed} after {g.number_of_moves} moves"
        if g.winner is not None:
            break
    assert g.winner is not None

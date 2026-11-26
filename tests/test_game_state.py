"""Game state: neighbours, win detection (DFS vs union-find vs bitboard), engine agreement, swap."""
import random
from collections import deque

import pytest

from agents.Group004.game_state import Hex
from src.Board import Board
from src.Colour import Colour
from src.Tile import Tile
from tests.conftest import import_or_skip, random_game_moves

N = Hex.SIZE
CONTRACT_OFFSETS = {(-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0)}


def bfs_winner(board, n):
    """Reference win check, independent of both the engine and union-find.
    board[r][c] in {0, 1 (RED, top-bottom), 2 (BLUE, left-right)}."""
    for side in (1, 2):
        starts = [(0, c) for c in range(n)] if side == 1 else [(r, 0) for r in range(n)]
        seen, q = set(), deque(s for s in starts if board[s[0]][s[1]] == side)
        seen.update(q)
        while q:
            r, c = q.popleft()
            if (side == 1 and r == n - 1) or (side == 2 and c == n - 1):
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
        uf = g.player_sides[g.winner] if g.winner is not None else None
        assert uf == ref, f"seed {seed} after {g.number_of_moves} moves"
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
    colour_of = {1: Colour.RED, 2: Colour.BLUE}
    for cell in random_game_moves(N, rng):
        side = g.player_sides[g.current_player]
        g.make_move(cell)
        b.set_tile_colour(cell[0], cell[1], colour_of[side])
        for s, col in colour_of.items():
            ours = g.winner is not None and g.player_sides[g.winner] == s
            assert b.has_ended(col) == ours, f"seed {seed}, {col} after {g.number_of_moves}"
        if g.winner is not None:
            break


def test_illegal_moves_rejected():
    g = Hex()
    assert g.make_move((0, 0))
    assert not g.make_move((0, 0))
    assert not g.make_move((-1, 0))
    assert not g.make_move((0, N))


def test_swap_keeps_stones_and_gives_blue_the_move():
    """Contract: swap swaps SIDES not stones; swapper becomes RED, BLUE moves next."""
    g = Hex()
    g.make_move((3, 4))  # player 1 places a RED stone
    before = [row[:] for row in g.board]
    g.swap()
    assert g.board == before
    assert g.player_sides[2] == 1  # player 2 (the swapper) is now RED/side 1
    assert g.player_sides[g.current_player] == 2  # BLUE moves next
    g.make_move((5, 5))
    assert g.board[5][5] == 2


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
    assert g.board[1][1] == 0 and g.number_of_moves == 1
    assert h.number_of_moves == 2


@pytest.mark.xfail(strict=True, reason="Hex.SIZE / UnionFind.SIZE are hard-coded to 11; 5x5 training needs a size argument")
def test_board_size_configurable():
    g = Hex(5)
    assert len(g.board) == 5

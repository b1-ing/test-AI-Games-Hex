"""The submitted agent: loads, plays a legal Move every turn as RED and BLUE, handles swaps."""
import os
import random
import subprocess
import sys

import pytest

import agents.Group004.agent as agent_mod
from src.Board import Board
from src.Colour import Colour
from src.Move import Move
from tests.conftest import ROOT

N = 11
CMD = os.path.join(ROOT, "agents", "Group004", "cmd.txt")


@pytest.fixture
def fast_search(monkeypatch):
    real = agent_mod.mcts_search
    monkeypatch.setattr(agent_mod, "mcts_search", lambda g, iters=1000, **kw: real(g, iters=40, **kw))


def agent_class():
    module, cls = open(CMD, encoding="utf-8").read().split("\n")[0].strip().split(" ")
    import importlib
    return getattr(importlib.import_module(module), cls)


def is_legal(move, board, turn):
    if type(move) is not Move:
        return False
    if move.x == -1 and move.y == -1:
        return turn == 2
    return 0 <= move.x < N and 0 <= move.y < N and board.tiles[move.x][move.y].colour is None


def test_cmd_txt_is_one_valid_line():
    raw = open(CMD, "rb").read()
    assert not raw.startswith(b"\xef\xbb\xbf")
    lines = [l for l in raw.decode().splitlines() if l.strip()]
    assert len(lines) == 1
    module, cls = lines[0].strip().split(" ")
    assert module.startswith("agents.Group004.")
    from src.AgentBase import AgentBase
    assert issubclass(agent_class(), AgentBase)


def test_agent_import_does_not_pull_in_training_code():
    code = ("import sys, agents.Group004.agent as a;"
            "bad=[m for m in sys.modules if m.startswith('agents.Group004.training')];"
            "print(bad); sys.exit(1 if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def play_engine_like_game(our_colour, opponent_swaps, seed):
    """Drive the agent the way src/Game.py does (swap swaps players and resets colours)."""
    random.seed(seed)
    rng = random.Random(seed + 99)
    agent = agent_class()(our_colour)
    board, to_move, turn, last = Board(N), Colour.RED, 1, None
    while True:
        ours = agent.colour == to_move
        if ours:
            m = agent.make_move(turn, board, last)
            assert is_legal(m, board, turn), f"illegal {m} on turn {turn}"
        elif turn == 2 and opponent_swaps:
            m = Move(-1, -1)
        else:
            empties = [(t.x, t.y) for row in board.tiles for t in row if t.colour is None]
            m = Move(*rng.choice(empties))
        if m.x == -1:
            # Game._make_move: players exchange colours, board unchanged, BLUE moves next
            agent.colour = Colour.opposite(agent.colour)
            to_move = Colour.BLUE
        else:
            board.set_tile_colour(m.x, m.y, to_move)
            if board.has_ended(to_move):
                return
            to_move = Colour.opposite(to_move)
        turn += 1
        last = m


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("colour", [Colour.RED, Colour.BLUE])
def test_legal_every_turn(fast_search, colour, seed):
    play_engine_like_game(colour, opponent_swaps=False, seed=seed)


@pytest.mark.parametrize("seed", range(3))
def test_legal_after_opponent_swaps(fast_search, seed):
    play_engine_like_game(Colour.RED, opponent_swaps=True, seed=seed)


def test_turn_two_may_swap(fast_search):
    board = Board(N)
    board.set_tile_colour(5, 5, Colour.RED)
    seen = set()
    for s in range(10):
        random.seed(s)
        a = agent_class()(Colour.BLUE)
        m = a.make_move(2, board, Move(5, 5))
        assert is_legal(m, board, 2)
        seen.add(m.x == -1)
    assert seen  # both branches are legal; which one fires is a design question (see REVIEW.md)


@pytest.mark.xfail(strict=True, reason="agent has no try/except fallback: a search exception loses the game")
def test_crash_fallback(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("search failed")
    monkeypatch.setattr(agent_mod, "mcts_search", boom)
    board = Board(N)
    m = agent_class()(Colour.RED).make_move(1, board, None)
    assert is_legal(m, board, 1)

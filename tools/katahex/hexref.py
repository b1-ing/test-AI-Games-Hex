"""Minimal standalone Hex referee (no dependency on agents/ or src/).

Conventions match agents/Group004: cell (r, c), r = row from the top; RED = 1 connects top (r=0) to bottom (r=n-1),
BLUE = 2 connects left (c=0) to right (c=n-1). Neighbour offsets are the same as game_state.get_neighbors.
"""
import numpy as np

RED, BLUE = 1, 2
OFFSETS = ((-1, 0), (-1, 1), (0, 1), (1, 0), (1, -1), (0, -1))


class HexBoard:
    def __init__(self, n=11):
        self.n = n
        self.board = np.zeros((n, n), np.int8)
        self.to_move = RED
        self.moves = 0
        self.winner = 0

    def play(self, cell):
        r, c = cell
        if self.winner or not (0 <= r < self.n and 0 <= c < self.n) or self.board[r, c]:
            raise ValueError(f"illegal move {cell}")
        self.board[r, c] = self.to_move
        self.moves += 1
        if self._connected(self.to_move):
            self.winner = self.to_move
        self.to_move = BLUE if self.to_move == RED else RED

    def _connected(self, colour):
        n, b = self.n, self.board
        if colour == RED:
            stack = [(0, c) for c in range(n) if b[0, c] == RED]
            done = lambda r, c: r == n - 1
        else:
            stack = [(r, 0) for r in range(n) if b[r, 0] == BLUE]
            done = lambda r, c: c == n - 1
        seen = set(stack)
        while stack:
            r, c = stack.pop()
            if done(r, c):
                return True
            for dr, dc in OFFSETS:
                q = (r + dr, c + dc)
                if 0 <= q[0] < n and 0 <= q[1] < n and q not in seen and b[q] == colour:
                    seen.add(q); stack.append(q)
        return False

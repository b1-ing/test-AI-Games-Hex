from src.Colour import Colour

OFFSETS=[(-1,1),(0,1),(1,0),(1,-1),(0,-1),(-1,0)]
BRIDGE=[((OFFSETS[i][0] + OFFSETS[(i + 1) % 6][0],
          OFFSETS[i][1] + OFFSETS[(i + 1) % 6][1]),
         OFFSETS[i],
         OFFSETS[(i + 1) % 6]) for i in range(6)]

def empties(game):
    n = game.SIZE
    return [(r, c) for r in range(n) for c in range(n) if game.board[r][c] is None]

def winning_move(game, colour):
    for cell in empties(game):
        g = game.clone()
        g.current_player = colour
        g.make_move(cell)
        if g.winner == colour:
            return cell
    return None


def tactical_move(game, opp_cell):
    me = game.current_player
    win = winning_move(game, me)
    if win:
        return win
    block = winning_move(game, Colour.opposite(me))
    if block:
        return block
    # if opp_cell is not None:
    #     return bridge_reply(game, opp_cell)
    return None

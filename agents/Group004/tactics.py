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


def win_move_counter(game,colour):
    winning_move_counter=0
    for cell in empties(game):
        g=game.clone()
        g.current_player=colour
        g.make_move(cell)
        if g.winner==colour:
            winning_move_counter+=1
        if winning_move_counter==2:
            # we only need 2. there could be a better move that gives us forced win with 3 positions, but it doesnt give us a faster win. so we can stop search at 2.
            break
    return winning_move_counter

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
    return double_threat(game)

def double_threat(game):
    # this function tries to set up a forced win.
    # suppose P1 plays A now, and can win in next move with B or C either. We want to find move A in this funciton
    # function only runs if there is NO immediate win. if there is an immediate win, that move is played as logic is handled in winning_move.

    color=game.current_player
    for cell in empties(game):
        g=game.clone()
        # potential move A played
        g.make_move(cell)

        if g.winner is not None:
            # already handled by calling order. extra check if called independently.
            continue

        win_moves_from_here=win_move_counter(g,color)
        if win_moves_from_here>=2:
            return cell
    return None
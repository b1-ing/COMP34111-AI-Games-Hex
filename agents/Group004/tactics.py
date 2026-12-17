from src.Colour import Colour

OFFSETS=[(-1,1),(0,1),(1,0),(1,-1),(0,-1),(-1,0)]
BRIDGE=[((OFFSETS[i][0] + OFFSETS[(i + 1) % 6][0],
          OFFSETS[i][1] + OFFSETS[(i + 1) % 6][1]),
         OFFSETS[i],
         OFFSETS[(i + 1) % 6]) for i in range(6)]

# The functions below give the same answers as playing every move on a cloned game
# (the old version, kept in test/test_group004_tactics.py as the reference), but read the
# board once instead of cloning it ~15,000 times per move. On positions from real games
# (M4 Pro, one core) tactical_move went from 54 ms to 0.3 ms per call.
#
# For one colour, every empty cell X gets two flags: does a stone on X reach that colour's
# first edge, and its second edge? It does if X lies on that edge or touches a friendly
# group that does. X is a winning move when both flags are set.


def empties(game):
    n = game.SIZE
    return [(r, c) for r in range(n) for c in range(n) if game.board[r][c] is None]


def _edges(cell, colour, n):
    """(on first edge, on second edge) for a stone of colour on cell.
    RED joins the top and bottom rows, BLUE the left and right columns."""
    line = cell[0] if colour == Colour.RED else cell[1]
    return line == 0, line == n - 1


def _analyse(game, colour):
    """Connectivity of colour's stones, read once from the board.

    Returns (cells, reach, libs):
      cells  empty cells in row-major order (the order the old code tried them in)
      reach  cell -> (reaches edge 1, reaches edge 2, ids of adjacent friendly groups)
      libs   group id -> set of empty cells next to that group
    """
    n, board = game.SIZE, game.board
    group = {}  # stone cell -> group id
    touch1, touch2, libs = [], [], []
    for r in range(n):
        for c in range(n):
            if board[r][c] != colour or (r, c) in group:
                continue
            gid = len(libs)
            t1 = t2 = False
            lib = set()
            group[(r, c)] = gid
            stack = [(r, c)]
            while stack:  # flood fill one group
                cell = stack.pop()
                e1, e2 = _edges(cell, colour, n)
                t1, t2 = t1 or e1, t2 or e2
                for dr, dc in OFFSETS:
                    nr, nc = cell[0] + dr, cell[1] + dc
                    if 0 <= nr < n and 0 <= nc < n:
                        v = board[nr][nc]
                        if v is None:
                            lib.add((nr, nc))
                        elif v == colour and (nr, nc) not in group:
                            group[(nr, nc)] = gid
                            stack.append((nr, nc))
            touch1.append(t1)
            touch2.append(t2)
            libs.append(lib)

    cells = []
    reach = {}
    for r in range(n):
        for c in range(n):
            if board[r][c] is not None:
                continue
            t1, t2 = _edges((r, c), colour, n)
            adjacent = set()
            for dr, dc in OFFSETS:
                gid = group.get((r + dr, c + dc))
                if gid is not None:
                    adjacent.add(gid)
                    t1, t2 = t1 or touch1[gid], t2 or touch2[gid]
            cells.append((r, c))
            reach[(r, c)] = (t1, t2, adjacent)
    return cells, reach, libs


def winning_move(game, colour):
    """First empty cell (row-major) where a stone of colour wins at once, else None."""
    cells, reach, _ = _analyse(game, colour)
    for cell in cells:
        t1, t2, _ = reach[cell]
        if t1 and t2:
            return cell
    return None


def win_move_counter(game,colour):
    """How many empty cells win at once for colour, counted up to 2."""
    cells, reach, _ = _analyse(game, colour)
    return min(2, sum(1 for cell in cells if reach[cell][0] and reach[cell][1]))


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
    #
    # Playing A merges A with its neighbouring groups into one group that reaches exactly
    # the edges A's own flags say. Only empty cells next to that group change their flags,
    # so after A the winning cells are the ones that already won, plus those neighbours
    # that now reach both edges.
    color = game.current_player
    n = game.SIZE
    cells, reach, libs = _analyse(game, color)
    already = {cell for cell in cells if reach[cell][0] and reach[cell][1]}
    for a in cells:
        f1, f2, adjacent = reach[a]
        if f1 and f2:
            # a wins at once: already handled by calling order. extra check if called independently.
            continue
        count = len(already)  # a is not in it, since a does not win
        if count >= 2:
            return a
        border = set()  # empty cells next to the group a joins
        for gid in adjacent:
            border |= libs[gid]
        for dr, dc in OFFSETS:
            nr, nc = a[0] + dr, a[1] + dc
            if 0 <= nr < n and 0 <= nc < n and game.board[nr][nc] is None:
                border.add((nr, nc))
        border.discard(a)
        for b in border:
            if b in already:
                continue
            t1, t2, _ = reach[b]
            if (t1 or f1) and (t2 or f2):
                count += 1
                if count >= 2:
                    return a
    return None

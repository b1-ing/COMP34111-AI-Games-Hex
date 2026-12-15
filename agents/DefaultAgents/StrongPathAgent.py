"""Two-ply tactical Hex opponent for benchmarking an AlphaZero agent.

Save as agents/Group004/StrongPathAgent.py. Uses only Python standard library.
"""

from collections import deque
from math import inf

from src.AgentBase import AgentBase
from src.Colour import Colour
from src.Move import Move

"""**StrongPathAgent** is a heuristic-based Hex opponent designed to provide a stronger
 benchmark than a random agent. It uses **0–1 BFS** to calculate the shortest path to victory, 
 prioritising moves that strengthen its own connections while blocking the opponent. It detects 
 immediate winning moves and uses **two-ply minimax with beam search** to evaluate promising 
 moves against the opponent's best responses. It also includes a simple swap-rule heuristic. 
 Unlike AlphaZero, it requires no training or neural network, making it a lightweight opponent 
 for evaluating our agent's performance.
"""
class StrongPathAgent(AgentBase):
    """Shortest-path heuristic + immediate tactics + 2-ply minimax.

    Red connects top-bottom; Blue connects left-right. Does not require
    PyTorch, checkpoint weights, or third-party dependencies.
    """

    NEIGHBOURS = ((-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0))
    BEAM_WIDTH = 8  # Number of our most promising moves examined more deeply

    def __init__(self, colour: Colour):
        super().__init__(colour)

    @classmethod
    def shortest_path(cls, cells, colour):
        """Minimum additional stones needed to connect the colour's edges."""
        n = len(cells)
        dist = [[inf] * n for _ in range(n)]
        queue = deque()
        starts = ((0, y) for y in range(n)) if colour == Colour.RED else ((x, 0) for x in range(n))

        for x, y in starts:
            occupant = cells[x][y]
            if occupant is not None and occupant != colour:
                continue
            d = 0 if occupant == colour else 1
            dist[x][y] = d
            if d == 0:
                queue.appendleft((x, y))
            else:
                queue.append((x, y))

        while queue:
            x, y = queue.popleft()
            d = dist[x][y]
            for dx, dy in cls.NEIGHBOURS:
                xx, yy = x + dx, y + dy
                if not (0 <= xx < n and 0 <= yy < n):
                    continue
                occupant = cells[xx][yy]
                if occupant is not None and occupant != colour:
                    continue
                extra = 0 if occupant == colour else 1
                new_d = d + extra
                if new_d < dist[xx][yy]:
                    dist[xx][yy] = new_d
                    if extra == 0:
                        queue.appendleft((xx, yy))
                    else:
                        queue.append((xx, yy))

        if colour == Colour.RED:
            return min(dist[n - 1])
        return min(dist[x][n - 1] for x in range(n))

    def evaluate(self, cells, other):
        ours = self.shortest_path(cells, self.colour)
        theirs = self.shortest_path(cells, other)
        if ours == 0:
            return 10000.0
        if theirs == 0:
            return -10000.0
        if ours == inf:
            return -9000.0
        if theirs == inf:
            return 9000.0
        # A smaller own connection distance is slightly more important
        # than a similarly sized increase to the opponent's distance.
        return 1.25 * theirs - 1.5 * ours

    def make_move(self, turn: int, board, opp_move) -> Move:
        cells = [[tile.colour for tile in row] for row in board.tiles]
        n = len(cells)
        other = Colour.BLUE if self.colour == Colour.RED else Colour.RED
        legal = [(x, y) for x in range(n) for y in range(n) if cells[x][y] is None]
        if not legal:
            raise RuntimeError("No legal moves available")

        # Blue's optional swap: take a centrally placed Red opening.
        # This is a heuristic, not an optimal pie-rule solver.
        if turn == 2 and self.colour == Colour.BLUE:
            occupied = [(x, y) for x in range(n) for y in range(n) if cells[x][y] is not None]
            if len(occupied) == 1:
                x, y = occupied[0]
                centre = (n - 1) / 2
                if abs(x - centre) + abs(y - centre) <= n * 0.45:
                    return Move(-1, -1)

        # 1. Detect wins immediately and score all our legal moves.
        centre = (n - 1) / 2
        first_scores = []
        for x, y in legal:
            cells[x][y] = self.colour
            score = self.evaluate(cells, other)
            cells[x][y] = None
            if score == 10000.0:
                return Move(x, y)
            tie_break = -0.01 * (abs(x - centre) + abs(y - centre))
            first_scores.append((score + tie_break, x, y))

        first_scores.sort(reverse=True)
        best_move = (first_scores[0][1], first_scores[0][2])
        best_worst_score = -inf

        # 2. For promising candidates, assume opponent chooses their
        # strongest reply (two-ply minimax). This catches simple traps
        # and blocks immediate opponent wins.
        for _, x, y in first_scores[:self.BEAM_WIDTH]:
            cells[x][y] = self.colour
            worst_reply = inf
            for xx, yy in legal:
                if (xx, yy) == (x, y):
                    continue
                cells[xx][yy] = other
                score = self.evaluate(cells, other)
                cells[xx][yy] = None
                if score < worst_reply:
                    worst_reply = score
                if worst_reply == -10000.0:
                    break
            cells[x][y] = None
            if worst_reply == inf:  # Last legal move
                worst_reply = self.evaluate(cells, other)
            if worst_reply > best_worst_score:
                best_worst_score = worst_reply
                best_move = (x, y)

        return Move(*best_move)

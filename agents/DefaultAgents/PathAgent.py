"""A deterministic, heuristic Hex opponent for benchmarking Group004's agent.

Place this file at agents/Group004/PathAgent.py in the Hex project.
"""

from heapq import heappush, heappop
from math import inf

from src.AgentBase import AgentBase
from src.Colour import Colour
from src.Move import Move

"""**PathAgent** is a heuristic-based Hex opponent designed to provide a
 stronger benchmark than a random agent. It uses **Dijkstra’s shortest-path algorithm** to 
 calculate the minimum number of additional stones needed to connect its winning edges. 
 It evaluates every legal move using **one-move lookahead**, prioritising moves that 
 shorten its own path while obstructing the opponent’s connection. 
 It also detects immediate winning moves and slightly favours central positions. 
 Unlike AlphaZero, it does not use neural networks, MCTS or training, making it a lightweight
   baseline for evaluating our agent’s performance."""
class PathAgent(AgentBase):
    """One-move lookahead using 0/1 shortest connection paths.

    Own stones cost 0, empty cells cost 1, and opposing stones are blocked.
    Chooses moves that shorten our route and obstruct the opponent's route.
    """

    def __init__(self, colour: Colour):
        super().__init__(colour)

    @staticmethod
    def shortest_path(board, colour):
        n = len(board)
        distances = [[inf] * n for _ in range(n)]
        heap = []

        def cost(x, y):
            occupant = board[x][y]
            if occupant is None:
                return 1
            if occupant == colour:
                return 0
            return inf

        # Red aims top to bottom; Blue aims left to right.
        starts = [(0, y) for y in range(n)] if colour == Colour.RED else [(x, 0) for x in range(n)]

        for x, y in starts:
            initial = cost(x, y)
            if initial != inf:
                distances[x][y] = initial
                heappush(heap, (initial, x, y))

        neighbours = ((-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0))
        while heap:
            distance, x, y = heappop(heap)
            if distance != distances[x][y]:
                continue
            if (colour == Colour.RED and x == n - 1) or (colour == Colour.BLUE and y == n - 1):
                return distance
            for dx, dy in neighbours:
                xx, yy = x + dx, y + dy
                if 0 <= xx < n and 0 <= yy < n:
                    new_distance = distance + cost(xx, yy)
                    if new_distance < distances[xx][yy]:
                        distances[xx][yy] = new_distance
                        heappush(heap, (new_distance, xx, yy))
        return inf

    def make_move(self, turn: int, board, opp_move):
        cells = [[tile.colour for tile in row] for row in board.tiles]
        n = len(cells)
        other = Colour.BLUE if self.colour == Colour.RED else Colour.RED
        centre = (n - 1) / 2
        best_score = -inf
        best_move = None

        for x in range(n):
            for y in range(n):
                if cells[x][y] is not None:
                    continue
                cells[x][y] = self.colour
                our_distance = self.shortest_path(cells, self.colour)
                their_distance = self.shortest_path(cells, other)
                cells[x][y] = None

                # A completed connection always wins; preventing a short
                # opponent connection is the next highest priority.
                if our_distance == 0:
                    return Move(x, y)
                score = -1.3 * our_distance + 1.0 * their_distance
                if their_distance == inf:
                    score += 1000
                score -= 0.015 * (abs(x - centre) + abs(y - centre))
                if score > best_score:
                    best_score = score
                    best_move = (x, y)

        if best_move is None:
            raise RuntimeError("No legal Hex moves remain")
        return Move(*best_move)

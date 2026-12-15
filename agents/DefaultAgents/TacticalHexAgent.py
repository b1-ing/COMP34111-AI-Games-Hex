"""Tactical Hex benchmark opponent (11x11, Python standard library only).

Install at agents/Group004/TacticalHexAgent.py.
Run: python Hex.py -p1 "agents.Group004.agent HexZeroAgent" -p2 "agents.Group004.TacticalHexAgent TacticalHexAgent"

Strategy:
* Exact immediate-win and forced-block detection.
* Hex shortest-connection search, including *virtual bridge* connections:
  two same-colour stones two steps apart with both common cells open
  form a robust connection (opponent cannot sever both in one turn).
* Selective three-ply minimax: our move, opponent reply, our response,
  with alpha-beta pruning and a limited candidate beam.
* Response search emphasizes critical path cells and nearby stones.
* Swap rule makes a conservative central-opening decision.

The bridge terms are an evaluation heuristic, NOT treated as actual wins.
No claim of competitive strength without benchmark matches.

**TacticalHexAgent** is a more advanced heuristic-based Hex opponent designed
 to provide a challenging benchmark for our AlphaZero agent. It uses
   **Dijkstra’s shortest-path algorithm with virtual bridge recognition** to evaluate
     connections and defensive opportunities. It combines **three-ply minimax search,
       alpha-beta pruning and selective beam search** to anticipate opponents’ moves 
       while reducing computational cost. It also detects immediate wins and threats, 
       uses a positional swap heuristic, and limits search time to two seconds per move.
         Unlike AlphaZero, it requires no training or neural network, making it a useful 
         tactical benchmark for evaluating our agent’s performance.

"""

from collections import deque
from heapq import heappop, heappush
from math import inf
from time import perf_counter

from src.AgentBase import AgentBase
from src.Colour import Colour
from src.Move import Move


class TacticalHexAgent(AgentBase):
    # Hex adjacency in the competition's (row, col) coordinates.
    OFFSETS = ((-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0))
    # Bound search time per move; tune this for your competition time budget.
    MAX_SEARCH_SECONDS = 2.0
    ROOT_BEAM = 9
    REPLY_BEAM = 6
    THIRD_BEAM = 5

    def __init__(self, colour):
        super().__init__(colour)
        self._geometry_size = None

    def _geometry(self, n):
        if self._geometry_size == n:
            return
        self._geometry_size = n
        self._neighbors = []
        for p in range(n * n):
            r, c = divmod(p, n)
            self._neighbors.append(tuple((r + dr) * n + (c + dc)
                for dr, dc in self.OFFSETS if 0 <= r + dr < n and 0 <= c + dc < n))
        self._bridges = [[] for _ in range(n * n)]
        for p in range(n * n):
            common = set(self._neighbors[p])
            for q in range(n * n):
                if q == p or q in common:
                    continue
                between = common.intersection(self._neighbors[q])
                if len(between) == 2:
                    self._bridges[p].append((q, tuple(between)))
        self._start = {
            Colour.RED: [c for c in range(n)],
            Colour.BLUE: [r * n for r in range(n)],
        }
        self._end = {
            Colour.RED: set((n - 1) * n + c for c in range(n)),
            Colour.BLUE: set(r * n + n - 1 for r in range(n)),
        }
        self._centre = (n - 1) / 2
        self._n = n

    def _real_win(self, cells, who):
        """Exact winner test: virtual bridges do not count as filled."""
        queue = deque(p for p in self._start[who] if cells[p] == who)
        seen = set(queue)
        while queue:
            p = queue.popleft()
            if p in self._end[who]:
                return True
            for q in self._neighbors[p]:
                if q not in seen and cells[q] == who:
                    seen.add(q)
                    queue.append(q)
        return False

    def _distance(self, cells, who, bridge=True):
        """Dijkstra cost: own stone=0, empty=1, enemy=blocked.

        A secure virtual bridge between two own stones costs 0.35 in
        evaluation. It never creates a fictitious immediate victory.
        """
        distance = [inf] * len(cells)
        heap = []
        for p in self._start[who]:
            if cells[p] != None and cells[p] != who:
                continue
            cost = 0.0 if cells[p] == who else 1.0
            distance[p] = cost
            heappush(heap, (cost, p))
        endpoints = self._end[who]
        while heap:
            d, p = heappop(heap)
            if d != distance[p]:
                continue
            if p in endpoints:
                return d
            for q in self._neighbors[p]:
                if cells[q] is not None and cells[q] != who:
                    continue
                new_d = d + (0.0 if cells[q] == who else 1.0)
                if new_d < distance[q]:
                    distance[q] = new_d
                    heappush(heap, (new_d, q))
            if bridge and cells[p] == who:
                for q, (a, b) in self._bridges[p]:
                    if cells[q] == who and cells[a] is None and cells[b] is None:
                        new_d = d + 0.35
                        if new_d < distance[q]:
                            distance[q] = new_d
                            heappush(heap, (new_d, q))
        return inf

    def _evaluate(self, cells, us, them):
        # Exact terminals take priority over heuristic connections.
        if self._real_win(cells, us):
            return 100000.0
        if self._real_win(cells, them):
            return -100000.0
        du = self._distance(cells, us)
        dt = self._distance(cells, them)
        if du == inf:
            return -50000.0
        if dt == inf:
            return 50000.0
        # Raw geometric distances plus virtual-bridge-aware distances.
        # More pressure on blocking imminent opponent connections.
        raw_u = self._distance(cells, us, bridge=False)
        raw_t = self._distance(cells, them, bridge=False)
        return 2.0 * (dt - du) + 0.50 * (raw_t - raw_u)

    def _candidate_moves(self, cells, who, other, width, deadline):
        """Rank legal moves with 1-ply assessment, retaining top candidates.

        Prioritise tactically important cells without restricting to only
        cells next to existing stones (which misses distant blocks).
        """
        moves = [p for p, value in enumerate(cells) if value is None]
        if not moves:
            return []
        ratings = []
        for p in moves:
            cells[p] = who
            # Search maximises for player 'who'; evaluator always passed
            # with 'who' as our side, so scores have consistent meaning.
            rating = self._evaluate(cells, who, other)
            cells[p] = None
            if rating >= 100000:
                return [p]
            r, c = divmod(p, self._n)
            centre_bias = -0.007 * (abs(r - self._centre) + abs(c - self._centre))
            ratings.append((rating + centre_bias, p))
            if perf_counter() > deadline:
                break
        ratings.sort(reverse=True)
        return [p for _, p in ratings[:width]] if ratings else moves[:width]

    def make_move(self, turn: int, board, opp_move):
        n = len(board.tiles)
        self._geometry(n)
        cells = [tile.colour for row in board.tiles for tile in row]
        us = self.colour
        them = Colour.BLUE if us == Colour.RED else Colour.RED
        legal = [p for p, value in enumerate(cells) if value is None]
        if not legal:
            raise RuntimeError('No legal moves')

        # At the swap opportunity a central opening tends to be strong.
        if turn == 2 and us == Colour.BLUE:
            stones = [p for p, value in enumerate(cells) if value is not None]
            if len(stones) == 1:
                r, c = divmod(stones[0], n)
                if abs(r - self._centre) + abs(c - self._centre) <= n * 0.35:
                    return Move(-1, -1)

        # Forced tactics cannot be missed by selective search.
        for p in legal:
            cells[p] = us
            won = self._real_win(cells, us)
            cells[p] = None
            if won:
                return Move(*divmod(p, n))
        threats = []
        for p in legal:
            cells[p] = them
            won = self._real_win(cells, them)
            cells[p] = None
            if won:
                threats.append(p)
        if len(threats) == 1:
            return Move(*divmod(threats[0], n))
        if len(threats) > 1:
            return Move(*divmod(threats[0], n))

        deadline = perf_counter() + self.MAX_SEARCH_SECONDS
        # Greedy fallback is always available in case the time budget expires.
        root_moves = self._candidate_moves(cells, us, them, self.ROOT_BEAM, deadline)
        if not root_moves:
            root_moves = legal[:1]
        best_p = root_moves[0]
        best_score = -inf

        # Our move -> opponent's best reply -> our best counter-response.
        # Use 2-ply evaluation as fallback if 3rd ply exceeds budget.
        for p in root_moves:
            if perf_counter() >= deadline:
                break
            cells[p] = us
            if self._real_win(cells, us):
                cells[p] = None
                return Move(*divmod(p, n))
            opponent_moves = self._candidate_moves(cells, them, us, self.REPLY_BEAM, deadline)
            worst_case = inf
            for q in opponent_moves:
                if perf_counter() >= deadline:
                    break
                cells[q] = them
                if self._real_win(cells, them):
                    response_score = -100000.0
                else:
                    response_score = self._evaluate(cells, us, them)
                    # Third ply: our best continuation, selectively searched.
                    if perf_counter() < deadline:
                        followups = self._candidate_moves(cells, us, them, self.THIRD_BEAM, deadline)
                        for r in followups:
                            cells[r] = us
                            response_score = max(response_score, self._evaluate(cells, us, them))
                            cells[r] = None
                            if response_score >= worst_case:
                                break  # alpha-beta-style pruning
                cells[q] = None
                worst_case = min(worst_case, response_score)
                if worst_case <= best_score:
                    break  # alpha-beta pruning: root move cannot improve
            if worst_case == inf:
                worst_case = self._evaluate(cells, us, them)
            cells[p] = None
            if worst_case > best_score:
                best_score, best_p = worst_case, p
        return Move(*divmod(best_p, n))

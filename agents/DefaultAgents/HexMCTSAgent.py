"""Independent MCTS/RAVE Hex benchmark opponent (no neural-network dependencies).

Install: agents/Group004/HexMCTSAgent.py
Run: python Hex.py -p1 "agents.Group004.agent HexZeroAgent" -p2 "agents.Group004.HexMCTSAgent HexMCTSAgent"

Core ideas:
- Monte Carlo Tree Search (UCT) with RAVE/AMAF rapid value estimates.
- Tactical checks for immediate wins and immediate forced blocks.
- Zero/one shortest-connection paths guide root expansion and rollouts.
- Incremental union-find gives exact, fast win detection in simulations.
- Time-bounded search, with a configurable exploration budget.

This is an independent, untrained opponent. Its strength is not validated
until you benchmark it against other agents in your actual game runner.
"""

from collections import deque
from math import log, sqrt
from random import Random
from time import perf_counter

from src.AgentBase import AgentBase
from src.Colour import Colour
from src.Move import Move


class _UF:
    __slots__ = ("parent", "rank")

    def __init__(self, size):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, x):
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, a, b):
        pa, pb = self.find(a), self.find(b)
        if pa == pb:
            return
        if self.rank[pa] < self.rank[pb]:
            pa, pb = pb, pa
        self.parent[pb] = pa
        if self.rank[pa] == self.rank[pb]:
            self.rank[pa] += 1

    def connected(self, a, b):
        return self.find(a) == self.find(b)


class _Node:
    __slots__ = ("parent", "move", "player", "visits", "wins", "children", "untried", "amaf_visits", "amaf_wins")

    def __init__(self, parent, move, player, untried):
        self.parent = parent
        self.move = move
        self.player = player  # Player whose turn it is in this node.
        self.visits = 0
        self.wins = 0.0  # Wins from player-to-move's perspective.
        self.children = {}
        self.untried = untried
        self.amaf_visits = {}
        self.amaf_wins = {}


class HexMCTSAgent(AgentBase):
    """MCTS with RAVE plus Hex shortest-path tactical guidance."""

    SEARCH_SECONDS = 2.2      # Increase for a tougher but slower opponent.
    MAX_SIMULATIONS = 5000
    EXPLORATION = 0.72
    RAVE_EQUIVALENCE = 280
    ROLLOUT_PATH_BIAS = 0.78

    def __init__(self, colour):
        super().__init__(colour)
        self.rng = Random()
        self._n = None

    def _geometry(self, n):
        if self._n == n:
            return
        self._n = n
        self._size = n * n
        offsets = ((-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0))
        self._neighbors = [tuple((r + dr) * n + c + dc
                                  for dr, dc in offsets
                                  if 0 <= r + dr < n and 0 <= c + dc < n)
                           for r in range(n) for c in range(n)]
        self._starts = [[c for c in range(n)], [r * n for r in range(n)]]
        self._ends = [set(range((n - 1) * n, n * n)),
                      set(r * n + (n - 1) for r in range(n))]
        self._centre = (n - 1) / 2

    def _setup_uf(self, cells):
        size = self._size
        ufs = (_UF(size + 2), _UF(size + 2))
        for p, owner in enumerate(cells):
            if owner >= 0:
                self._place(cells, ufs, p, owner, new=False)
        return ufs

    def _place(self, cells, ufs, p, player, new=True):
        if new:
            cells[p] = player
        uf = ufs[player]
        if p in self._starts[player]:
            uf.union(p, self._size)
        if p in self._ends[player]:
            uf.union(p, self._size + 1)
        for q in self._neighbors[p]:
            if cells[q] == player:
                uf.union(p, q)
        return uf.connected(self._size, self._size + 1)

    def _winning_moves(self, cells, player):
        """Exact one-move wins, not heuristic virtual connections."""
        size = self._size
        result = []
        for p, owner in enumerate(cells):
            if owner != -1:
                continue
            cells[p] = player
            queue = deque(q for q in self._starts[player] if cells[q] == player)
            seen = set(queue)
            win = False
            while queue:
                q = queue.popleft()
                if q in self._ends[player]:
                    win = True
                    break
                for r in self._neighbors[q]:
                    if r not in seen and cells[r] == player:
                        seen.add(r)
                        queue.append(r)
            cells[p] = -1
            if win:
                result.append(p)
        return result

    def _shortest_path_cells(self, cells, player):
        """Return one cheapest connection route (own stones=0, empty=1)."""
        enemy = 1 - player
        dist = [10**8] * self._size
        previous = [-1] * self._size
        queue = deque()
        for p in self._starts[player]:
            if cells[p] == enemy:
                continue
            cost = int(cells[p] == -1)
            dist[p] = cost
            if cost == 0:
                queue.appendleft(p)
            else:
                queue.append(p)
        target = None
        while queue:
            p = queue.popleft()
            if p in self._ends[player]:
                target = p
                break
            for q in self._neighbors[p]:
                if cells[q] == enemy:
                    continue
                cost = int(cells[q] == -1)
                d = dist[p] + cost
                if d < dist[q]:
                    dist[q] = d
                    previous[q] = p
                    if cost == 0:
                        queue.appendleft(q)
                    else:
                        queue.append(q)
        if target is None:
            return []
        path = []
        while target != -1:
            if cells[target] == -1:
                path.append(target)
            target = previous[target]
        return path

    def _rank_moves(self, cells, available, player):
        """Prioritise critical path cells, neighbour support and centrality."""
        own = set(self._shortest_path_cells(cells, player))
        enemy = set(self._shortest_path_cells(cells, 1 - player))
        ranked = []
        for p in available:
            own_neighbors = sum(cells[q] == player for q in self._neighbors[p])
            enemy_neighbors = sum(cells[q] == 1 - player for q in self._neighbors[p])
            r, c = divmod(p, self._n)
            score = (2.5 * (p in own) + 2.0 * (p in enemy)
                     + 0.17 * own_neighbors + 0.14 * enemy_neighbors
                     - 0.035 * (abs(r - self._centre) + abs(c - self._centre)))
            ranked.append((score + self.rng.random() * 0.025, p))
        ranked.sort(reverse=True)
        return [p for _, p in ranked]

    def _rollout(self, cells, ufs, available, player, moves_played):
        """Complete a playout; paths recalculated occasionally, not per move."""
        priority = {0: [], 1: []}
        ply = 0
        while available:
            if not priority[player] or ply % 12 == 0:
                priority[player] = self._shortest_path_cells(cells, player)
            picks = priority[player]
            if picks and self.rng.random() < self.ROLLOUT_PATH_BIAS:
                p = self.rng.choice(picks)
                if cells[p] != -1:
                    p = self.rng.choice(available)
            else:
                p = self.rng.choice(available)
            available.remove(p)
            moves_played.append((player, p))
            won = self._place(cells, ufs, p, player)
            if won:
                return player
            player = 1 - player
            ply += 1
        # Hex has no draws; this is a defensive fallback for malformed boards.
        return 1 - player

    def _select(self, node):
        best_score, best = -1e30, None
        log_visits = log(node.visits + 1)
        for move, child in node.children.items():
            n = child.visits
            direct = 1.0 - child.wins / n if n else 0.5
            amaf_n = node.amaf_visits.get(move, 0)
            amaf = node.amaf_wins.get(move, 0.0) / amaf_n if amaf_n else 0.5
            beta = amaf_n / (amaf_n + n + amaf_n * n / self.RAVE_EQUIVALENCE) if amaf_n else 0.0
            score = ((1.0 - beta) * direct + beta * amaf
                     + self.EXPLORATION * sqrt(log_visits / n))
            if score > best_score:
                best_score, best = score, child
        return best

    def _search(self, board, player, seconds):
        deadline = perf_counter() + seconds
        legal = [p for p, value in enumerate(board) if value == -1]
        root = _Node(None, None, player, self._rank_moves(board, legal, player))
        iterations = 0
        while iterations < self.MAX_SIMULATIONS and perf_counter() < deadline:
            cells = board.copy()
            available = legal.copy()
            ufs = self._setup_uf(cells)
            node = root
            history = []
            visited = [root]
            winner = None
            # Selection and one-node expansion.
            while True:
                if node.untried:
                    p = node.untried.pop(0)
                    available.remove(p)
                    history.append((node.player, p))
                    won = self._place(cells, ufs, p, node.player)
                    child_player = 1 - node.player
                    child = _Node(node, p, child_player,
                                  self._rank_moves(cells, available, child_player) if not won else [])
                    node.children[p] = child
                    node = child
                    visited.append(node)
                    if won:
                        winner = 1 - child_player
                    break
                if not node.children:
                    break
                child = self._select(node)
                p = child.move
                available.remove(p)
                history.append((node.player, p))
                won = self._place(cells, ufs, p, node.player)
                node = child
                visited.append(node)
                if won:
                    winner = 1 - node.player
                    break
            if winner is None:
                winner = self._rollout(cells, ufs, available, node.player, history)
            # AMAF: moves made later by a node's player get credit for this result.
            for idx, visited_node in enumerate(visited):
                visited_node.visits += 1
                if winner == visited_node.player:
                    visited_node.wins += 1
                # Only later moves count towards the RAVE estimate.
                if idx == 0:
                    later = history
                else:
                    later = history[idx:]
                seen = set()
                for who, p in later:
                    if who != visited_node.player or p in seen:
                        continue
                    seen.add(p)
                    visited_node.amaf_visits[p] = visited_node.amaf_visits.get(p, 0) + 1
                    if winner == who:
                        visited_node.amaf_wins[p] = visited_node.amaf_wins.get(p, 0) + 1
            iterations += 1
        if not root.children:
            return root.untried[0] if root.untried else legal[0]
        # Most visits is more robust than choosing the highest noisy win rate.
        return max(root.children.items(), key=lambda item: item[1].visits)[0]

    def make_move(self, turn, board, opp_move):
        n = len(board.tiles)
        self._geometry(n)
        cells = [(-1 if tile.colour is None else
                  0 if tile.colour == Colour.RED else 1)
                 for row in board.tiles for tile in row]
        us = 0 if self.colour == Colour.RED else 1
        legal = [p for p, v in enumerate(cells) if v == -1]
        if not legal:
            raise RuntimeError("No legal moves")

        # On an empty board, use a balanced central opening rather than
        # wasting search on symmetric empty-board alternatives.
        if len(legal) == self._size:
            return Move(n // 2, n // 2 - 1)

        # Pie rule: swapping a strong central opening is often beneficial.
        if turn == 2 and us == 1 and sum(v != -1 for v in cells) == 1:
            opening = next(p for p, v in enumerate(cells) if v != -1)
            r, c = divmod(opening, n)
            if abs(r - self._centre) + abs(c - self._centre) <= n * 0.28:
                return Move(-1, -1)

        # Do not leave immediate wins or one-move threats to noisy sampling.
        wins = self._winning_moves(cells, us)
        if wins:
            return Move(*divmod(wins[0], n))
        opponent_wins = self._winning_moves(cells, 1 - us)
        if opponent_wins:
            # One unavoidable threat: block it; several threats: choose the
            # intersection with our path if possible.
            if len(opponent_wins) == 1:
                return Move(*divmod(opponent_wins[0], n))
            own_path = set(self._shortest_path_cells(cells, us))
            selected = next((p for p in opponent_wins if p in own_path), opponent_wins[0])
            return Move(*divmod(selected, n))

        p = self._search(cells, us, self.SEARCH_SECONDS)
        return Move(*divmod(p, n))

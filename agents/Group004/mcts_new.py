# implementing generalised mcts based on the alphazero pseudocode
# source: https://gist.github.com/erenon/cb42f6656e5e04e854e6f44a7ac54023

import random
import numpy as np

from math import log, sqrt
from agents.Group004.game_state import Hex
from agents.Group004.inference import predict_batch
from src.Colour import Colour

# hyperparameters, now lives in config.py
c_base = 19652
c_init = 1.25
NUM_SAMPLING_MOVES = 10
DIRICHLET_ALPHA = 0.1   # todo: tune
EXPLORATION_FRACTION = 0.25
NUM_SIMULATIONS = 800
VIRTUAL_LOSS = 1


def apply_virtual_loss(path, sign):
    for node in path:
        node.visit_count += sign * VIRTUAL_LOSS
        node.value_sum -= sign * VIRTUAL_LOSS


class Node:
    __slots__ = ("visit_count", "to_play", "prior", "value_sum", "children", "proven")

    def __init__(self, prior):
        self.visit_count = 0
        self.to_play = -1
        self.prior = prior
        self.value_sum = 0
        self.children = {}
        self.proven = 0  # +1 win / -1 loss for the player who moved into this node

    def expanded(self):
        return len(self.children) > 0

    def value(self):
        if self.visit_count == 0:
            return 0
        return self.value_sum / self.visit_count

    def q(self):
        return self.proven if self.proven else self.value()


def ucb_score(parent: Node, child: Node):
    pb_c = log((parent.visit_count + c_base + 1) / c_base) + c_init
    pb_c *= sqrt(parent.visit_count) / (child.visit_count + 1)
    prior_score = pb_c * child.prior
    value_score = child.q()
    return prior_score + value_score


def select_action(game: Hex, root, training=False, temp_moves=NUM_SAMPLING_MOVES):
    if not training:
        for action, child in root.children.items():
            if child.proven == 1:  # proven win
                return action
        alive = [(a, c) for a, c in root.children.items() if c.proven != -1]
        if alive:  # most-visited move that isn't refuted
            return max(alive, key=lambda item: item[1].visit_count)[0]

    actions = list(root.children.keys())
    visits = [child.visit_count for child in root.children.values()]

    if training and game.number_of_moves < temp_moves:
        return random.choices(actions, weights=visits)[0]

    return actions[visits.index(max(visits))]


def select_child(node: Node):
    alive = [item for item in node.children.items() if item[1].proven != -1]
    action, child = max(
        alive or node.children.items(),  # every move loses: plain PUCT
        key=lambda item: ucb_score(node, item[1])
    )
    return action, child


def evaluate(node, game, nnet):
    # no softmax as predict_batch does this
    policies, values = predict_batch([game], nnet)

    expand(node, game, policies[0])
    return float(values[0])


def expand(node, game, policy):
    node.to_play = game.current_player

    for r in range(game.SIZE):
        for c in range(game.SIZE):
            if game.board[r][c] is None:
                node.children[(r, c)] = Node(
                    policy[r * game.SIZE + c]
                )


def all_children_lost(node):
    return all(child.proven == -1 for child in node.children.values())


def backpropagate(search_path, value, leaf_label=0):
    # node stores value for player who moved into it, not player about to play.
    # with leaf_label (+1/-1) the leaf is proven, and the label climbs while it can.
    proving = leaf_label != 0
    if proving:
        search_path[-1].proven = leaf_label
        value = leaf_label

    for i in range(len(search_path) - 1, -1, -1):
        node = search_path[i]
        node.value_sum += value
        node.visit_count += 1
        if proving and i > 0:
            parent = search_path[i - 1]
            if parent.proven:
                proving = False
            elif node.proven == 1:
                parent.proven = -1
            elif node.proven == -1 and all_children_lost(parent):
                parent.proven = 1
            else:
                proving = False
        value = -value


def count_winning_cells(game, colour, cap=2):
    """(count up to cap, first winning cell or None) for colour, using its union-find."""
    n = game.SIZE
    groups = game.p1_groups if colour == Colour.RED else game.p2_groups
    root1 = groups.find_parent(groups.EDGE1)
    root2 = groups.find_parent(groups.EDGE2)
    board = game.board
    count, first = 0, None
    for r in range(n):
        row = board[r]
        for c in range(n):
            if row[c] is not None:
                continue
            line = r if colour == Colour.RED else c
            e1, e2 = line == 0, line == n - 1
            for dr, dc in ((-1, 1), (0, 1), (1, 0), (1, -1), (0, -1), (-1, 0)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < n and 0 <= nc < n and board[nr][nc] == colour:
                    root = groups.find_parent(nr * n + nc)
                    e1 = e1 or root == root1
                    e2 = e2 or root == root2
            if e1 and e2:
                if count == 0:
                    first = (r, c)
                count += 1
                if count >= cap:
                    return count, first
    return count, first


def leaf_check(game):
    """(label, block): label -1/+1 if the leaf is proven, block = the one cell the side to move must play."""
    me = game.current_player
    if count_winning_cells(game, me, 1)[0]:
        return -1, None  # side to move wins next move
    threats, block = count_winning_cells(game, Colour.opposite(me), 2)
    if threats >= 2:
        return 1, None   # can only block one threat
    return 0, (block if threats == 1 else None)


def add_exploration_noise(
    node: Node,
    alpha=DIRICHLET_ALPHA,
    frac=EXPLORATION_FRACTION
):
    # ONLY FOR SELF PLAY
    # adds random bias to neural prior for the root note
    # during exploration
    # could use epsilon-greedy but this can make player
    # make terrible moves at critical moments
    # biases policy evaluation mechanism
    # https://jonathan-laurent.github.io/AlphaZero.jl/stable/reference/mcts/

    children = node.children.values()
    noise = np.random.dirichlet(
        [alpha] * len(node.children)
    )

    for child, n in zip(children, noise):
        child.prior = child.prior * (1 - frac) + n * frac


def select_leaf(root, game):
    # the bit of puct mcts inside the simulation loop

    node = root
    scratch_game = game.clone()
    search_path = [node]

    while node.expanded():
        action, node = select_child(node)
        scratch_game.make_move(action)
        search_path.append(node)

    if scratch_game.winner is not None:
        backpropagate(search_path, 1)
        return None

    return search_path, scratch_game


def run_mcts(cfg, game, nnet, training=False):
    root = Node(0)
    evaluate(root, game, nnet)

    if training:
        add_exploration_noise(
            root,
            cfg.dirichlet_alpha,
            cfg.dirichlet_frac
        )

    for _ in range(cfg.num_simulations):
        node = root
        scratch_game = game.clone()
        search_path = [node]

        while node.expanded():
            action, node = select_child(node)
            scratch_game.make_move(action)
            search_path.append(node)

        if scratch_game.winner is not None:
            backpropagate(search_path, 1)
        else:
            value = evaluate(node, scratch_game, nnet)
            backpropagate(search_path, -value)

    temp_moves = cfg.temp_moves if training else 0

    action = select_action(
        game, root, training, temp_moves
    )

    return action, root


def run_mcts_batched(cfg, game, nnet, batch_size=16, root=None):
    if root is None:
        root = Node(0)
    if not root.expanded() and not root.proven:
        evaluate(root, game, nnet)
    done = sum(child.visit_count for child in root.children.values())

    while done < cfg.num_simulations and not root.proven:
        paths, leaves, games, blocks = [], [], [], []
        seen = set()

        for _ in range(
            min(batch_size, cfg.num_simulations - done)
        ):
            if root.proven:  # solved earlier in this batch
                break
            node = root
            scratch_game = game.clone()
            search_path = [node]

            while node.expanded() and not node.proven:
                action, node = select_child(node)
                scratch_game.make_move(action)
                search_path.append(node)

            done += 1

            if node.proven:
                backpropagate(search_path, node.proven, node.proven)
                continue

            if scratch_game.winner is not None:
                backpropagate(search_path, 1, 1)
                continue

            label, block = leaf_check(scratch_game)
            if label:
                backpropagate(search_path, label, label)
                continue

            if id(node) in seen:
                done -= 1
                break

            seen.add(id(node))
            apply_virtual_loss(search_path, +1)

            paths.append(search_path)
            leaves.append(node)
            games.append(scratch_game)
            blocks.append(block)

        if not leaves:
            continue

        policies, values = predict_batch(games, nnet)

        for path, leaf, leaf_game, policy, value, block in zip(
            paths, leaves, games, policies, values, blocks
        ):
            apply_virtual_loss(path, -1)
            expand(leaf, leaf_game, policy)
            if block is not None:  # forced: every other move loses
                for action, child in leaf.children.items():
                    if action != block:
                        child.proven = -1
            backpropagate(path, -float(value))

    action = select_action(game, root, training=False)

    return action, root

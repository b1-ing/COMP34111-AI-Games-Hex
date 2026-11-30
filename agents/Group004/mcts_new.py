# implementing generalised mcts based on the alphazero pseudocode
# source: https://gist.github.com/erenon/cb42f6656e5e04e854e6f44a7ac54023

import random
import numpy as np

from math import log, sqrt
from agents.Group004.game_state import Hex
from agents.Group004.inference import predict_batch
from src.Colour import Colour

# hyperparameters
c_base = 19652
c_init = 1.25
NUM_SAMPLING_MOVES = 10
DIRICHLET_ALPHA = 0.1   # todo: tune
EXPLORATION_FRACTION = 0.25
NUM_SIMULATIONS = 800

class Node:
    def __init__(self, prior):
        self.visit_count = 0
        self.to_play = -1
        self.prior = prior
        self.value_sum = 0
        self.children = {}

    def expanded(self):
        return len(self.children) > 0

    def value(self):
        if self.visit_count == 0:
            return 0
        return self.value_sum / self.visit_count

def ucb_score(parent: Node, child: Node):
    pb_c = log((parent.visit_count + c_base + 1) / c_base) + c_init
    pb_c *= sqrt(parent.visit_count) / (child.visit_count + 1)
    prior_score = pb_c * child.prior
    value_score = child.value()
    return prior_score + value_score

def select_action(game: Hex, root):
    actions = list(root.children.keys())
    visits = [child.visit_count for child in root.children.values()]
    if game.number_of_moves < NUM_SAMPLING_MOVES:
        return random.choices(actions, weights=visits)[0]
    return actions[visits.index(max(visits))]

def select_child(node: Node):
    action, child = max(node.children.items(),
                        key=lambda item: ucb_score(node, item[1]))
    return action, child

def evaluate(node, game, nnet):
    # no softmax as predict_batch does this
    policies, values = predict_batch([game], nnet)
    policy = policies[0]
    node.to_play = game.current_player
    for r in range(game.SIZE):
        for c in range(game.SIZE):
            if game.board[r][c] is None:
                node.children[(r, c)] = Node(policy[r * game.SIZE + c])
    return float(values[0])

def backpropagate(search_path, value, to_play):
    # value is represented differently to pseudocode
    # node stores value for player who moved into it, not player about to play
    # however the research paper suggests -1 to 1 scale...
    # if we have poor search performance (potentially underexploring nodes)
    # it is likely to do with c_init being initialised wrong
    # todo: verify this logic makes sense!
    for node in search_path:
        node.value_sum += -value if node.to_play == to_play else value
        node.visit_count += 1

def add_exploration_noise(node: Node):
    # ONLY FOR SELF PLAY
    # adds random bias to neural prior for the root note during exploration
    # could use epsilon-greedy but this can make player make terrible moves at critical moments
    # biases policy evaluation mechanism
    # https://jonathan-laurent.github.io/AlphaZero.jl/stable/reference/mcts/

    children = node.children.values()    # values not keys skips lookup
    noise = np.random.dirichlet([DIRICHLET_ALPHA] * len(node.children))
    for child, n in zip(children, noise):
        child.prior = child.prior * (1 - EXPLORATION_FRACTION) + n * EXPLORATION_FRACTION

def run_mcts(game, nnet, training=False):
    root = Node(0)
    evaluate(root, game, nnet)
    if training: add_exploration_noise(root)
    for _ in range(NUM_SIMULATIONS):
        node = root
        scratch_game = game.clone()
        search_path = [node]

        while node.expanded():
            action, node = select_child(node)
            scratch_game.make_move(action)
            search_path.append(node)

        if scratch_game.winner is not None:
            node.to_play = Colour.opposite(scratch_game.winner)
            backpropagate(search_path, 1, scratch_game.winner)
        else:
            value = evaluate(node, scratch_game, nnet)
            backpropagate(search_path, value, scratch_game.current_player)
    return select_action(game, root), root
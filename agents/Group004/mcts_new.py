# implementing generalised mcts based on the alphazero pseudocode
# source: https://gist.github.com/erenon/cb42f6656e5e04e854e6f44a7ac54023

from math import log, sqrt

from agents.Group004.game_state import Hex


c_base = 19652
c_init = 1.25
NUM_SAMPLING_MOVES = 10


class Node():
    def __init__(self, prior):
        self.visit_count = 0
        self.to_play = -1
        self.prior = prior
        self.value_sum = 0
        self.children = {}

    def expanded(self):
        return len(self.children)

    def value(self):
        if self.visit_count == 0:
            return 0
        return self.value_sum / self.visit_count

def run_mcts(game: Hex, network):
    root = Node(0)

def ucb_score(parent: Node, child: Node):
    pb_c = log((parent.visit_count + c_base + 1) / c_base) + c_init
    pb_c *= sqrt(parent.visit_count) / (child.visit_count + 1)
    prior_score = pb_c * child.prior
    value_score = child.value()
    return prior_score + value_score

def select_action(game, root):
    actions = list(root.children.keys())

def select_child(node: Node):
    action, child = max(node.children.items(),
                        key=lambda item: ucb_score(node, item[1]))
    return action, child

def evaluate(node, game, network):
    value, policy_logits = network.predict_batch()
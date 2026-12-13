#include "mcts.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace hex {

double ucb_score(const Config& cfg, const Node& parent, const Node& child) {
    double pb_c = std::log((parent.visit_count + cfg.c_base + 1) / cfg.c_base) + cfg.c_init;
    pb_c *= std::sqrt(static_cast<double>(parent.visit_count)) / (child.visit_count + 1);
    const double prior_score = pb_c * child.prior;
    const double value_score = child.value();
    return prior_score + value_score;
}

Node* select_child(const Config& cfg, Node& node) {
    Node*  best = nullptr;
    double best_score = -std::numeric_limits<double>::infinity();
    for (Node& child : node.children) {
        const double s = ucb_score(cfg, node, child);
        if (s > best_score) { best_score = s; best = &child; }
    }
    return best;

void expand(Node& node, const Hex& game, const float* policy) {
    node.to_play = game.current_player;
    int empty = 0;
    for (int i = 0; i < CELLS; ++i) empty += (game.board[i] == EMPTY);
    node.children.reserve(empty);
    for (int r = 0; r < SIZE; ++r)
        for (int c = 0; c < SIZE; ++c)
            if (game.board[r * SIZE + c] == EMPTY)
                node.children.emplace_back(policy[r * SIZE + c], r * SIZE + c);
}
};
}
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
    Node*  fallback = nullptr; 
    double best_score = -std::numeric_limits<double>::infinity();
    double fallback_score = best_score;
    for (Node& child : node.children) {
        const double s = ucb_score(cfg, node, child);
        if (s > fallback_score) { fallback_score = s; fallback = &child; }
        if (child.proven != -1 && s > best_score) { best_score = s; best = &child; }
    }
    return best ? best : fallback;
}
 
 
 
void expand(Node& node, const Hex& game, const float* policy) {
    node.to_play = game.current_player;
    int empty = 0;
    for (int i = 0; i < CELLS; ++i) empty += (game.board[i] == EMPTY);
    node.children.reserve(empty);       //reserve space for every child; keeps pointers tidy
    //easier than functional style or argmax
    for (int r = 0; r < SIZE; ++r)
        for (int c = 0; c < SIZE; ++c)
            if (game.board[r * SIZE + c] == EMPTY)
                node.children.emplace_back(policy[r * SIZE + c], r * SIZE + c);
}
 
 
static bool all_children_lost(const Node& node) {
    for (const Node& child : node.children)
        if (child.proven != -1) return false;
    return true;
}
 
// void backpropagate(const std::vector<Node*>& search_path, double value) {
//     for (auto it = search_path.rbegin(); it != search_path.rend(); ++it) {
//         (*it)->value_sum   += value;
//         (*it)->visit_count += 1;
//         value = -value;
//     }
// }
 
void backpropagate(const std::vector<Node*>& search_path, double value, int8_t leaf_label) {
    bool proving = leaf_label != 0;
    if (proving) {
        search_path.back()->proven = leaf_label;
        value = leaf_label;                      // back up the exact result
    }
    for (int i = (int)search_path.size() - 1; i >= 0; --i) {
        Node* node = search_path[i];
        node->value_sum   += value;
        node->visit_count += 1;
        if (proving && i > 0) {
            Node* parent = search_path[i - 1];
            if (parent->proven)  proving = false; 
            else if (node->proven == +1) parent->proven = -1;
            else if (node->proven == -1 && all_children_lost(*parent)) parent->proven = +1;
            else  proving = false;  
        }
        value = -value;
    }
}
 
void apply_virtual_loss(const Config& cfg, const std::vector<Node*>& path, int sign) {
    for (Node* node : path) {
        //virtual loss double, visit count int
        node->visit_count += static_cast<int>(sign * cfg.virtual_loss);
        node->value_sum   -= sign * cfg.virtual_loss;
    }
}
 
MCTS::MCTS(Config cfg) : cfg_(cfg), root_(0.0) {}
 
//reset function is new to clear node but we probably don't need 
void MCTS::reset(const Hex& game) {
    if (game.winner != EMPTY) throw std::invalid_argument("game is already over");
    game_ = game;
    root_ = Node(0.0);
    done_ = 0;
    pending_.clear();
    root_pending_ = false;
}
 
// Keep the branch for a move actually played. No pending paths may point into it.
bool MCTS::advance(int row, int col) {
    if (!pending_.empty()) throw std::logic_error("backup() before advancing");
    if (!game_.is_valid_move(row, col)) return false;
    const int action = row * SIZE + col;
    for (Node& child : root_.children) {
        if (child.action != action) continue;
        game_.make_move(row, col);
        // Detach before replacing the parent that owns this child.
        Node next_root = std::move(child);
        root_ = std::move(next_root);
        done_ = 0;
        for (const Node& reply : root_.children) done_ += reply.visit_count;
        return true;
    }
    return false;
}
 
//python equivalent is in run_mcts_batched
int MCTS::select_leaves(int batch_size, int num_simulations) {
    if (!pending_.empty()) throw std::logic_error("backup() the previous batch first");
 
    if (!root_.expanded()) {
        pending_.push_back({{&root_}, game_});
        root_pending_ = true;
        return 1;
    }
 
    if (root_.proven) return 0;                       // root already solved
 
    const int n = std::min(batch_size, num_simulations - done_);
    for (int i = 0; i < n; ++i) {
        if (root_.proven) break;                      // solved earlier in this batch
        Node* node = &root_;
        Hex scratch_game = game_;
        std::vector<Node*> search_path{node};
 
        while (node->expanded() && !node->proven) {   // stop at solved nodes
            node = select_child(cfg_, *node);
            scratch_game.make_move(node->action / SIZE, node->action % SIZE);
            search_path.push_back(node);
        }
        done_ += 1;
 
        if (node->proven) { backpropagate(search_path, node->proven, node->proven); continue; }
        if (scratch_game.winner != EMPTY) { backpropagate(search_path, 1, cfg_.use_solver ? +1 : 0); continue; }
 
        // leaf check (solver only)
        int block = -1, threats = 0;
        if (cfg_.use_solver) {
            const int8_t me = scratch_game.current_player, opp = opposite(me);
            if (scratch_game.count_winning_cells(me, 1) > 0) {
                backpropagate(search_path, -1, -1);       // side to move wins next move
                continue;
            }
            threats = scratch_game.count_winning_cells(opp, 2, &block);
            if (threats >= 2) {
                backpropagate(search_path, 1, +1);        // two threats, can only block one
                continue;
            }
        }
 
        if (is_pending(node)) { done_ -= 1; break; }
 
        apply_virtual_loss(cfg_, search_path, +1);
        pending_.push_back({std::move(search_path), scratch_game, threats == 1 ? block : -1});
    }
    return static_cast<int>(pending_.size());
}
void MCTS::backup(const float* policies, const float* values, int n) {
    if (n != static_cast<int>(pending_.size())) throw std::invalid_argument("batch size mismatch");
 
    if (root_pending_) {
        expand(root_, game_, policies);
        root_pending_ = false;
        pending_.clear();
        return;
    }
 
    for (int i = 0; i < n; ++i) {
        Pending& p = pending_[i];
        apply_virtual_loss(cfg_, p.path, -1);
        Node& leaf = *p.path.back();
        expand(leaf, p.game, policies + static_cast<size_t>(i) * CELLS);
        if (p.block >= 0)                            
            for (Node& child : leaf.children)
                if (child.action != p.block) child.proven = -1;
        backpropagate(p.path, -static_cast<double>(values[i]));
    }
    pending_.clear();
}
 
//add_exploration_noise from mcts_new, for a root that may have been reused via advance()
bool MCTS::add_root_noise(const float* noise, double frac) {
    if (!root_.expanded()) return false;
    for (Node& child : root_.children)
        child.prior = child.prior * (1 - frac) + noise[child.action] * frac;
    return true;
}
 
 
//select_action with training=false
int MCTS::best_action() const {
    if (!root_.expanded()) throw std::logic_error("root not expanded");
    const Node* best = nullptr;
    for (const Node& child : root_.children) {
        if (child.proven == +1) return child.action;          // proven win: play it
        if (child.proven == -1) continue;                     // refuted: skip
        if (!best || child.visit_count > best->visit_count) best = &child;
    }
    if (!best)                                                // every move loses
        for (const Node& child : root_.children)
            if (!best || child.visit_count > best->visit_count) best = &child;
    return best->action;
}
 
//for debugging
std::vector<int> MCTS::visit_counts() const {
    std::vector<int> v(CELLS, 0);
    for (const Node& child : root_.children) v[child.action] = child.visit_count;
    return v;
}
 
bool MCTS::is_pending(const Node* node) const {
    for (const Pending& p : pending_)
        if (p.path.back() == node) return true;
    return false;
}
 
void MCTS::write_batch(int8_t* boards, int8_t* players) const {
    for (size_t i = 0; i < pending_.size(); ++i) {
        const Hex& g = pending_[i].game;
        std::copy(g.board.begin(), g.board.end(), boards + i * CELLS);
        players[i] = g.current_player;
    }
}
 
}
import sys
 
import numpy as np
 
from agents.Group004.inference import board_array, colour_id, predict_arrays
 
try:
    from agents.Group004 import hexmcts
except ImportError as e:
    hexmcts = None
    print(f"[mcts_fast] C++ module not available, using Python MCTS: {e}", file=sys.stderr)
 
 
def advance_tree(root, action):
    if root is None or action is None:
        return None
    if hexmcts is not None and isinstance(root, hexmcts.MCTS):
        return root if root.advance(*action) else None
    return root.children.get(action)
 
 
def run_mcts_batched(cfg, game, nnet, batch_size=16, root=None):
    if hexmcts is None:
        from agents.Group004.mcts_new import run_mcts_batched as python_version
        return python_version(cfg, game, nnet, batch_size, root=root)
 
    tree = root
    if tree is None:
        tree = hexmcts.MCTS(use_solver=getattr(cfg, "use_solver", True))
        tree.reset(board_array(game.board), colour_id(game.current_player))
 
    use_stop = getattr(cfg, "use_stop", False)                   # flag from agent.SEARCH
    min_sims = getattr(cfg, "min_sims", cfg.num_simulations)     # STOP can't fire before this
    stop_factor = getattr(cfg, "stop_factor", 1.0)
 
    while tree.simulations_done < cfg.num_simulations and not tree.root_proven:           # while done < num_simulations
        boards, players = tree.select_leaves(batch_size, cfg.num_simulations)
        if len(boards) == 0:                                     # if not leaves: continue
            continue
 
        policies, values = predict_arrays(boards, players, nnet)  # predict_batch(games, nnet)
 
        tree.backup(policies, values)                            # expand + backpropagate
 
        # STOP: end early once the runner-up can't overtake the best move
        done = tree.simulations_done                             # includes reused visits
        if use_stop and done >= min_sims:
            second, best = np.partition(tree.visit_counts(), -2)[-2:]
            if best - second > (cfg.num_simulations - done) * stop_factor:
                break
 
    action = tree.best_action()                                  # select_action(training=False)
 
    return action, tree
 
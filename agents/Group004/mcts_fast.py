import sys
from time import perf_counter
from types import SimpleNamespace

from agents.Group004.inference import board_array, colour_id, predict_arrays

try:
    from agents.Group004 import hexmcts
except ImportError as e:
    hexmcts = None
    print(f"[mcts_fast] C++ module not available, using Python MCTS: {e}", file=sys.stderr)


def run_mcts_batched(cfg, game, nnet, batch_size=16):
    if hexmcts is None:
        from agents.Group004.mcts_new import run_mcts_batched as python_version
        return python_version(cfg, game, nnet, batch_size)

    start = perf_counter()
    inference_time = 0.0
    inference_calls = 0

    tree = hexmcts.MCTS()                                        # root = Node(0)
    tree.reset(board_array(game.board), colour_id(game.current_player))

    while tree.simulations_done < cfg.num_simulations:           # while done < num_simulations
        boards, players = tree.select_leaves(batch_size, cfg.num_simulations)
        if len(boards) == 0:                                     # if not leaves: continue
            continue

        t = perf_counter()
        policies, values = predict_arrays(boards, players, nnet)  # predict_batch(games, nnet)
        inference_time += perf_counter() - t
        inference_calls += 1

        tree.backup(policies, values)                            # expand + backpropagate

    action = tree.best_action()                                  # select_action(training=False)

    total = perf_counter() - start
    #BELOW children={} is to deal with no tree reuse!!!
    root = SimpleNamespace( children={}, timing={
        "total_mcts_time": total,
        "inference_time": inference_time,
        "exclusive_mcts_time": total - inference_time,
        "inference_calls": inference_calls,
    })
    return action, root
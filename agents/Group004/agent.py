 
from random import choice
 
from src.AgentBase import AgentBase
from src.Board import Board
from src.Colour import Colour
from src.Move import Move
import torch
import os
from types import SimpleNamespace
from agents.Group004.timing_profiler import profile_move
 
from agents.Group004.game_state import Hex
from agents.Group004.net import HexNet, fold_bn
from agents.Group004.inference import (
    predict_batch,
    get_opening_move,
    should_swap_opening
)
from agents.Group004.mcts_new import run_mcts
from agents.Group004.mcts_fast import advance_tree, run_mcts_batched
from agents.Group004.tactics import tactical_move
 
WEIGHTS = os.path.join(os.path.dirname(__file__), "weights", "best.pt")
ENABLE_TIMING = True
 
# chose between 'FULL'(Deterministic profiling of individual function calls - high overhead)
# 'TIMING' ( Lightweight component-level timing for main function calls we want to be monitored with minimal overhead)
# 'OFF' No profiling
PROFILING_MODE = "OFF"
 
# ---- search flags: flip these to test variants ----
SEARCH = dict(
    use_solver=True,    # True: MCTS-solver win/loss labels. False: plain MCTS
    use_stop=True,      # True: STOP early-stopping, up to max_sims. False: flat flat_sims every move
    use_schedule=False, # True: stone/Q sim schedule (SIM_SCHEDULE) sets each move's sim cap
    max_sims=350,       # cap per move when use_stop=True
    min_sims=64,        # STOP can't fire before this many sims
    stop_factor=1.0,    # 1.0 = never changes the chosen move; >1 stops earlier (faster, riskier)
    flat_sims=200,      # sims per move when use_stop=False
)
 
# stone/Q schedule, used only when SEARCH["use_schedule"] is True.
# With use_stop also True, STOP can still end each move early under this cap.
SIM_SCHEDULE = dict(
    early_max_stones=20,  early_sims=128,
    late_min_stones=50,   mid_sims=250,  late_sims=64,
    decided_q=0.9,        decided_sims=64,
    swing_q=0.3,          swing_mult=2.0,
    max_sims=400,         min_reuse_visits=32,
)
 
def make_search_cfg(flags):
    if flags["use_stop"]:
        return SimpleNamespace(use_solver=flags["use_solver"], use_stop=True,
                               use_schedule=flags["use_schedule"],
                               num_simulations=flags["max_sims"],
                               min_sims=flags["min_sims"], stop_factor=flags["stop_factor"])
    return SimpleNamespace(use_solver=flags["use_solver"], use_stop=False,
                           use_schedule=flags["use_schedule"],
                           num_simulations=flags["flat_sims"])
 
 
class HexZeroAgent(AgentBase):
    """This class describes the default Hex agent. It will randomly send a
    valid move at each turn, and it will choose to swap with a 50% chance.
 
    The class inherits from AgentBase, which is an abstract class.
    The AgentBase contains the colour property which you can use to get the agent's colour.
    You must implement the make_move method to make the agent functional.
    You CANNOT modify the AgentBase class, otherwise your agent might not function.
    """
 
    def __init__(self, colour: Colour):
        super().__init__(colour)
        ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        try:
            torch.set_num_threads(min(8, len(os.sched_getaffinity(0)))) #ensure we are within limits of docker image
        except AttributeError:
            torch.set_num_threads(min(8, os.cpu_count() or 1))
        self.nnet = HexNet(**ckpt["config"])
        self.nnet.load_state_dict(ckpt["net"])
        self.nnet.eval()
        fold_bn(self.nnet)
        self.cfg = make_search_cfg(SEARCH)
        self.prev_q = None
        self.reply_tree = None
 
    @profile_move(mode=PROFILING_MODE if ENABLE_TIMING else "OFF")
    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        previous_tree = self.reply_tree
        self.reply_tree = None
        # try:
            # P1: Select a precomputed opening move
        if turn == 1:
            return Move(*get_opening_move())
 
        game = self.convert_board(board)
 
        # P2: Use the precomputed swap strategy
        if turn == 2:
            if should_swap_opening(game):
                return Move(-1, -1)
 
        opp = (opp_move.x, opp_move.y) if opp_move is not None and opp_move.x >= 0 else None
        quick = tactical_move(game, opp)
        if quick is not None:
            return Move(*quick)
 
        # Normal MCTS search: up to the sim cap, STOP early inside run_mcts_batched if use_stop
        root = advance_tree(previous_tree, opp)
 
        if self.cfg.use_schedule:
            stones = sum(t.colour is not None for row in board.tiles for t in row)
            q_now = None
            if root is not None and getattr(root, "simulations_done", 0) >= SIM_SCHEDULE["min_reuse_visits"]:
                q_now = root.root_q
            self.cfg.num_simulations = self.pick_sims(stones, q_now, self.prev_q)
 
        action, root = run_mcts_batched(self.cfg, game, self.nnet, batch_size=16, root=root)
        self.prev_q = getattr(root, "root_q", None)
        self.reply_tree = advance_tree(root, action)
 
        return Move(*action)
 
        # need to uncomment for submission
        # except Exception:
        #     import traceback, sys
        #     traceback.print_exc(file=sys.stderr)
        #     for row in board.tiles:
        #         for tile in row:
        #             if tile.colour is None:
        #                 return Move(tile.x, tile.y)
 
    @staticmethod
    def pick_sims(stones, root_q=None, prev_q=None, s=SIM_SCHEDULE):
        if stones < s["early_max_stones"]:   n = s["early_sims"]
        elif stones >= s["late_min_stones"]: n = s["late_sims"]
        else:                                n = s["mid_sims"]
        if root_q is not None and abs(root_q) > s["decided_q"]:
            n = min(n, s["decided_sims"])
        if root_q is not None and prev_q is not None and abs(root_q - prev_q) > s["swing_q"]:
            n = int(n * s["swing_mult"])
        return min(n, s["max_sims"])
 
    def convert_board(self, board):
        game = Hex()
 
        for row in board.tiles:
            for tile in row:
                if tile.colour is not None:
                    game.current_player = tile.colour
                    game.make_move((tile.x, tile.y))
 
        game.current_player = self.colour
        game.swap_available = (
            sum(tile.colour is not None
                for row in board.tiles
                for tile in row) == 1
            and self.colour == Colour.BLUE
        )
 
        return game
 
 
# ---- 2x2 ablation agents: each overrides SEARCH flags ----
class _Variant(HexZeroAgent):
    FLAGS = {}
    def __init__(self, colour: Colour):
        super().__init__(colour)
        self.cfg = make_search_cfg({**SEARCH, **self.FLAGS})
 
class BaselineAgent(_Variant): FLAGS = dict(use_solver=False, use_stop=False, use_schedule=False)  # flat sims, no labels
class SolverAgent(_Variant):   FLAGS = dict(use_solver=True,  use_stop=False, use_schedule=False)  # A: labels only
class StopAgent(_Variant):     FLAGS = dict(use_solver=False, use_stop=True,  use_schedule=False)  # B: STOP only
class BothAgent(_Variant):     FLAGS = dict(use_solver=True,  use_stop=True,  use_schedule=False)  # C: labels + STOP
class ScheduleAgent(_Variant):       FLAGS = dict(use_solver=False, use_stop=False, use_schedule=True)  # schedule only
class SolverScheduleAgent(_Variant): FLAGS = dict(use_solver=True,  use_stop=False, use_schedule=True)  # labels + schedule
 
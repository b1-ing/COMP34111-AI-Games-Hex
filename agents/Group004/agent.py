from random import choice

from src.AgentBase import AgentBase
from src.Board import Board
from src.Colour import Colour
from src.Move import Move
import torch
import os
from types import SimpleNamespace

from agents.Group004.game_state import Hex
from agents.Group004.net import HexNet
from agents.Group004.inference import predict_batch
from agents.Group004.mcts_new import run_mcts
import psutil
import time
import atexit
import os
import csv
import sys
WEIGHTS = os.path.join(os.path.dirname(__file__), "weights", "best.pt")
SIMS = 200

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
        self.cfg = SimpleNamespace(num_simulations=SIMS)
        self.process = psutil.Process(os.getpid())
        self.start_time = time.perf_counter()
        self.start_cpu = self.process.cpu_times()

        self.move_times = []
        self.peak_ram = 0

        atexit.register(self.save_stats)
    
    def get_opponent(self):
        args = sys.argv

        for i, arg in enumerate(args):
            if arg in ("-p1", "-p2") and i + 1 < len(args):
                player = args[i + 1]

                if "HexZeroAgent" not in player:
                    return player.split()[-1]

        return "Unknown"
    
    def save_stats(self):
        if not self.move_times:
            return

        cpu = self.process.cpu_times()
        cpu_time = (
            cpu.user + cpu.system
            - self.start_cpu.user - self.start_cpu.system
        )

        total_time = time.perf_counter() - self.start_time

        stats = {
            "Opponent": self.get_opponent(),
            "Moves": len(self.move_times),
            "Total Runtime (s)": round(total_time, 3),
            "Average CPU (%)": round(cpu_time / total_time * 100, 2),
            "Peak Observed RAM (MB)": round(self.peak_ram, 2),
            "Average Move Time (s)": round(sum(self.move_times) / len(self.move_times), 3),
            "Max Move Time (s)": round(max(self.move_times), 3),
        }

        file = os.path.join(os.path.dirname(__file__), "performance_stats.csv")

        write_header = not os.path.exists(file) or os.path.getsize(file) == 0

        with open(file, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=stats.keys())

            if write_header:
                writer.writeheader()

            writer.writerow(stats)

        print("Stats saved to:", file, flush=True)
        
    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        """The game engine will call this method to request a move from the agent.
        If the agent is to make the first move, opp_move will be None.
        If the opponent has made a move, opp_move will contain the opponent's move.
        If the opponent has made a swap move, opp_move will contain a Move object with x=-1 and y=-1,
        the game engine will alwhat so change your colour to the opponent colour.

        Args:
            turn (int): The current turn
            board (Board): The current board state
            opp_move (Move | None): The opponent's last move

        Returns:
            Move: The agent's move
        """
        start = time.perf_counter()
        try:
            game = self.convert_board(board)
            if turn == 2:
                if self.should_swap(game, self.nnet):
                    return Move(-1, -1)
            action, _ = run_mcts(self.cfg, game, self.nnet, training=False)
            self.move_times.append(time.perf_counter() - start)

            ram = self.process.memory_info().rss / (1024 ** 2)
            self.peak_ram = max(self.peak_ram, ram)
            return Move(*action)
        except Exception:
            import sys, traceback
            traceback.print_exc(file=sys.stderr)
            for row in board.tiles:  # never crash: play any empty cell
                for tile in row:
                    if tile.colour is None:
                        self.move_times.append(time.perf_counter() - start)

                        ram = self.process.memory_info().rss / (1024 ** 2)
                        self.peak_ram = max(self.peak_ram, ram)
                        return Move(tile.x, tile.y)
    
 
    def should_swap(self, game, nnet):
        policies, values = predict_batch([game], nnet)

        value = values[0].item()

        return value < -0.3
    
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
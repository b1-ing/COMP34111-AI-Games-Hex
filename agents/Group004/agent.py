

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
<<<<<<< HEAD
from agents.Group004.inference import (
    predict_batch,
    get_opening_move,
    should_swap_opening
)
from agents.Group004.mcts_new import run_mcts, run_mcts_batched
from agents.Group004.tactics import tactical_move

=======
from agents.Group004.inference import predict_batch
from agents.Group004.mcts_new import run_mcts
import os
import csv
>>>>>>> 75931c0 ( logging)
import json
import time
from pathlib import Path

WEIGHTS = os.path.join(os.path.dirname(__file__), "weights", "best.pt")
SIMS = 600


class HexZeroAgent(AgentBase):
    def __init__(self, colour: Colour):
        super().__init__(colour)
        self.initial_colour = colour.name
        weights = os.environ.get(f"HEX_WEIGHTS_{self.initial_colour}", WEIGHTS)
        ckpt = torch.load(weights, map_location="cpu", weights_only=True)

        try:
            torch.set_num_threads(min(8, len(os.sched_getaffinity(0))))
        except AttributeError:
            torch.set_num_threads(min(8, os.cpu_count() or 1))

        self.nnet = HexNet(**ckpt["config"])
        self.nnet.load_state_dict(ckpt["net"])
        self.nnet.eval()
        self.cfg = SimpleNamespace(num_simulations=SIMS)

        # Monitoring is enabled only by the benchmark script.
        stats_dir = os.environ.get("HEX_BENCHMARK_STATS_DIR")
        self.stats_path = (
            Path(stats_dir) / f"{self.initial_colour}.json"
            if stats_dir else None
        )

        if self.stats_path is not None:
            import psutil
            self.process = psutil.Process(os.getpid())
            self.move_times = []
            self.cpu_seconds = 0.0
            self.peak_ram = 0.0
            self.fallbacks = 0
            self._save_stats()

    def _save_stats(self):
        # Save after each move: the engine may kill agent processes at game end.
        self.peak_ram = max(
            self.peak_ram,
            self.process.memory_info().rss / (1024 ** 2)
        )

        total = sum(self.move_times)

        stats = {
            "pid": os.getpid(),
            "moves": len(self.move_times),
            "active_seconds": round(total, 6),
            "avg_cpu_percent": round(100 * self.cpu_seconds / total, 2) if total else None,
            "peak_observed_rss_mib": round(self.peak_ram, 2),
            "avg_move_seconds": round(total / len(self.move_times), 6) if self.move_times else None,
            "max_move_seconds": round(max(self.move_times), 6) if self.move_times else None,
            "fallbacks": self.fallbacks,
        }

        temp = self.stats_path.with_suffix(".tmp")
        temp.write_text(json.dumps(stats), encoding="utf-8")
        temp.replace(self.stats_path)

    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:

        if self.stats_path is not None:
            start = time.perf_counter()
            cpu_start = self.process.cpu_times()

        try:
            # P1: Select a precomputed opening move
            if turn == 1:
                try:
                    opening_move = get_opening_move()

                    if opening_move is not None:
                        r, c = opening_move

                        if (
                            0 <= r < board.size
                            and 0 <= c < board.size
                            and board.tiles[r][c].colour is None
                        ):
                            return Move(r, c)

                except (OSError, ValueError, KeyError, IndexError, TypeError):
                    pass

            game = self.convert_board(board)

            # Opening book: P2's swap decision

            # P2: Use the precomputed swap strategy
            if turn == 2:
                try:
                    swap = should_swap_opening(game)
                    print(f"[OPENING BOOK] Swap decision: {swap}",
              flush=True)
                except (OSError, ValueError, KeyError, IndexError, TypeError):
                    print(f"[OPENING BOOK] Failed: {e}", flush=True)
                    swap = self.should_swap(game, self.nnet)

                if swap:
                try:
                    swap = should_swap_opening(game)
                except (OSError, ValueError, KeyError, IndexError, TypeError):
                    swap = self.should_swap(game, self.nnet)

                if swap:
                    return Move(-1, -1)

            # Normal MCTS search
<<<<<<< HEAD

            # Check for tactical moves
            opp = (
                (opp_move.x, opp_move.y)
                if opp_move is not None and opp_move.x >= 0
                else None
            )

            quick = tactical_move(game, opp)

            if quick is not None:
                return Move(*quick)

            # Normal batched MCTS search
            action, _ = run_mcts_batched(
                self.cfg,
                game,
                self.nnet,
                batch_size=16
            )

=======
            action, root = run_mcts(
                self.cfg, game, self.nnet, training=False
            )

            stats = root.timing

            # Record MCTS vs neural network execution time
            file = os.environ.get(
                "HEX_TIMING_FILE",
                os.path.join(
                    os.path.dirname(__file__),
                    "turn_timing_temp.csv"
                )
            )

            timing_stats = {
                "Turn": turn,
                "Colour": self.colour.name,
                "Total MCTS Time (s)": round(stats["total_mcts_time"], 6),
                "Neural Network Time (s)": round(stats["inference_time"], 6),
                "Exclusive MCTS Time (s)": round(stats["exclusive_mcts_time"], 6),
                "Neural Network Calls": stats["inference_calls"],
                "Neural Network Time (%)": round(
                    100 * stats["inference_time"] / stats["total_mcts_time"], 2
                ),
                "Exclusive MCTS Time (%)": round(
                    100 * stats["exclusive_mcts_time"] / stats["total_mcts_time"], 2
                )
            }

            write_header = not os.path.exists(file) or os.path.getsize(file) == 0

            with open(file, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=timing_stats.keys())

                if write_header:
                    writer.writeheader()

                writer.writerow(timing_stats)

>>>>>>> 75931c0 ( logging)
            return Move(*action)


        except Exception:
            import traceback, sys
            traceback.print_exc(file=sys.stderr)

            if self.stats_path is not None:
                self.fallbacks += 1

            for row in board.tiles:
                for tile in row:
                    if tile.colour is None:
                        return Move(tile.x, tile.y)


        finally:
            if self.stats_path is not None:
                elapsed = time.perf_counter() - start
                cpu_end = self.process.cpu_times()

                self.move_times.append(elapsed)

                self.cpu_seconds += (
                    cpu_end.user + cpu_end.system
                    - cpu_start.user - cpu_start.system
                )

                try:
                    self._save_stats()
                except OSError:
                    import traceback
                    traceback.print_exc()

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

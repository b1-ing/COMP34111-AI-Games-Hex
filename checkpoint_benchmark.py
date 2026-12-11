import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = ROOT / "runs" / "11x11_main" 
RESULTS = ROOT / "checkpoint_results.csv"
AGENT = "agents.Group004.agent HexZeroAgent"
GAMES_PER_SIDE = 1
SEED = 42
MATCH_TIMEOUT = 900  # seconds; external watchdog

METRICS = ["moves", "active_seconds", "avg_cpu_percent",
           "peak_observed_rss_mib", "avg_move_seconds", "max_move_seconds", "fallbacks"]
FIELDS = ["match_id", "earlier_checkpoint", "later_checkpoint", "red_checkpoint",
          "blue_checkpoint", "seed", "swap_occurred", "winner_colour", "winner_checkpoint",
          "win_method", "later_checkpoint_won", "match_runtime_seconds", "status",
          "resource_scope", "shared_peak_observed_rss_mib", "red_engine_move_seconds",
          "blue_engine_move_seconds", "return_code", "engine_warnings"]
FIELDS += [f"{side}_{metric}" for side in ("red", "blue") for metric in METRICS]


def parse_game_log(path, red, blue):
    winner = method = None
    swapped = None
    times = {}
    warnings = []
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("#"):
                warnings.append(line)
                continue
            parts = line.split(",")
            if parts[0] == "winner" and len(parts) == 3:
                winner, method = parts[1:]
            elif len(parts) == 2 and parts[0] in (red, blue):
                try:
                    times[parts[0]] = int(parts[1]) / 1e9
                except ValueError:
                    pass
            elif parts[0] == "1" and swapped is None:
                swapped = False
            elif parts[0] == "2" and len(parts) >= 4:
                # Game._make_move logs RED on turn 2 only when a swap occurs.
                if parts[2].startswith("RED"):
                    swapped = True
                elif parts[2].startswith("BLUE"):
                    swapped = False
    return winner, method, swapped, times, warnings


def read_stats(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def run_match(earlier, later, red, blue, seed):
    with tempfile.TemporaryDirectory(prefix="hex_bench_") as folder:
        directory = Path(folder)
        game_log = directory / "game.log"
        console = directory / "console.log"
        env = os.environ.copy()
        env.update(HEX_WEIGHTS_RED=str(red.resolve()),
                   HEX_WEIGHTS_BLUE=str(blue.resolve()),
                   HEX_BENCHMARK_STATS_DIR=str(directory.resolve()))
        command = [sys.executable, "Hex.py", "-p1", AGENT, "-p2", AGENT,
                   "-p1Name", red.stem, "-p2Name", blue.stem,
                   "--seed", str(seed), "-l", str(game_log)]
        start = time.perf_counter()
        code = None
        status = "completed"
        with console.open("w", encoding="utf-8") as out:
            try:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=out,
                                        stderr=subprocess.STDOUT, timeout=MATCH_TIMEOUT)
                code = result.returncode
                if code != 0:
                    status = "engine_failed"
            except subprocess.TimeoutExpired:
                status = "watchdog_timeout"
            except OSError as exc:
                status = "launch_failed"
                out.write(str(exc))
        elapsed = time.perf_counter() - start
        winner, method, swapped, times, warnings = parse_game_log(game_log, red.stem, blue.stem)
        if winner not in (red.stem, blue.stem):
            winner = None
            if status == "completed":
                status = "missing_result"
        elif status == "completed" and method != "WIN":
            status = method.lower() if method else "unknown_result"
        winner_colour = None
        if winner and swapped is not None and method != "FAILED_LOAD":
            winner_colour = "RED" if (winner == red.stem) != swapped else "BLUE"
        red_stats = read_stats(directory / "RED.json")
        blue_stats = read_stats(directory / "BLUE.json")
        shared = bool(red_stats and blue_stats and red_stats.get("pid") == blue_stats.get("pid"))
        scope = "shared_process" if shared else ("separate_processes" if red_stats and blue_stats else "incomplete")
        row = dict(match_id=uuid4().hex, earlier_checkpoint=earlier.name,
                   later_checkpoint=later.name, red_checkpoint=red.name, blue_checkpoint=blue.name,
                   seed=seed, swap_occurred=swapped, winner_colour=winner_colour,
                   winner_checkpoint=winner + ".pt" if winner else None, win_method=method,
                   later_checkpoint_won=(winner == later.stem) if winner and method == "WIN" and status == "completed" else None,
                   match_runtime_seconds=round(elapsed, 3), status=status, resource_scope=scope,
                   shared_peak_observed_rss_mib=max(red_stats.get("peak_observed_rss_mib", 0), blue_stats.get("peak_observed_rss_mib", 0)) if shared else None,
                   red_engine_move_seconds=times.get(red.stem), blue_engine_move_seconds=times.get(blue.stem),
                   return_code=code, engine_warnings=" | ".join(warnings))
        for side, stats in (("red", red_stats), ("blue", blue_stats)):
            for metric in METRICS:
                row[f"{side}_{metric}"] = None if shared and metric == "peak_observed_rss_mib" else stats.get(metric)
        if status != "completed" or not red_stats or not blue_stats:
            tail = console.read_text(encoding="utf-8", errors="replace").splitlines()[-12:]
            row["engine_warnings"] += " | " + " | ".join(tail)
        return row


def main():
    checkpoints = sorted((p for p in CHECKPOINT_DIR.glob("round_*.pt")
                          if re.fullmatch(r"round_\d+", p.stem)),
                         key=lambda p: int(p.stem.split("_")[-1]))
    if len(checkpoints) < 2:
        raise SystemExit(f"Need at least two round_*.pt files in {CHECKPOINT_DIR}")
    pairs = list(zip(checkpoints, checkpoints[1:]))
    total = len(pairs) * 2 * GAMES_PER_SIDE
    if RESULTS.exists() and RESULTS.stat().st_size:
        with RESULTS.open(newline="", encoding="utf-8") as f:
            if next(csv.reader(f), []) != FIELDS:
                raise SystemExit("Existing CSV has different columns; rename it before running.")
    count = 0
    print(f"Found {len(checkpoints)} checkpoints; running {total} matches.", flush=True)
    with RESULTS.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if f.tell() == 0:
            writer.writeheader()
            f.flush()
        for earlier, later in pairs:
            for game in range(GAMES_PER_SIDE):
                for red, blue in ((earlier, later), (later, earlier)):
                    count += 1
                    print(f"[{count}/{total}] RED {red.stem} vs BLUE {blue.stem}", flush=True)
                    row = run_match(earlier, later, red, blue, SEED + game)
                    writer.writerow(row)
                    f.flush()
                    print(f"Winner: {row['winner_checkpoint']} | {row['status']} | {row['match_runtime_seconds']}s", flush=True)
    print(f"Results: {RESULTS}")


if __name__ == "__main__":
    main()

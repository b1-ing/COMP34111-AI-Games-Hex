
import csv
import os
import sys
import subprocess
import tempfile

from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent

OUTPUT = (
    ROOT / "agents" / "Group004"
    / "mcts_vs_neural_network_time_taken.csv"
)

NUM_GAMES = 10

AGENT = "agents.Group004.agent HexZeroAgent"
OPPONENT = "agents.DefaultAgents.NaiveAgent NaiveAgent"

results = []
all_moves = []


def summarise_moves(moves):

    total = mean(
        float(m["Total MCTS Time (s)"])
        for m in moves
    )

    nn = mean(
        float(m["Neural Network Time (s)"])
        for m in moves
    )

    mcts = mean(
        float(m["Exclusive MCTS Time (s)"])
        for m in moves
    )

    calls = mean(
        float(m["Neural Network Calls"])
        for m in moves
    )

    return {
        "Measured Moves": len(moves),
        "Avg Total Time (s)": round(total, 6),
        "Avg NN Time (s)": round(nn, 6),
        "Avg MCTS Time (s)": round(mcts, 6),
        "Avg NN Calls": round(calls, 2),
        "NN Time (%)": round(
            100 * nn / total, 2
        ),
        "MCTS Time (%)": round(
            100 * mcts / total, 2
        )
    }


def save_results(rows):

    with open(OUTPUT, "w", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    for game in range(1, NUM_GAMES + 1):

        is_red = game % 2 == 1
        colour = "RED" if is_red else "BLUE"

        p1 = AGENT if is_red else OPPONENT
        p2 = OPPONENT if is_red else AGENT

        p1_name = "HexZero" if is_red else "Naive"
        p2_name = "Naive" if is_red else "HexZero"

        print(
            f"\nGame {game}/{NUM_GAMES} | "
            f"Playing as {colour}",
            flush=True
        )

        with tempfile.TemporaryDirectory() as tmp:

            timing_file = Path(tmp) / "timing.csv"
            game_log = Path(tmp) / "game.log"

            env = os.environ.copy()
            env["HEX_TIMING_FILE"] = str(timing_file)

            process = subprocess.run(
                [
                    sys.executable,
                    "Hex.py",
                    "-p1", p1,
                    "-p2", p2,
                    "-p1Name", p1_name,
                    "-p2Name", p2_name,
                    "--seed", str(42 + game),
                    "-l", str(game_log)
                ],
                cwd=ROOT,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )

            winner = "Unknown"
            win_method = "Unknown"

            if game_log.exists():
                with open(game_log) as f:
                    for line in f:
                        if line.startswith("winner,"):
                            parts = line.strip().split(",")
                            winner = parts[1]
                            win_method = parts[2]

            if not timing_file.exists():
                print("No timing data collected.")
                continue

            with open(timing_file, newline="") as f:
                reader = csv.DictReader(f)
                print("CSV columns:", reader.fieldnames, flush=True)
                moves = list(reader)

            if (
                not moves
                or process.returncode != 0
                or win_method != "WIN"
            ):
                print(
                    f"Game excluded: {win_method}"
                )
                continue

            summary = summarise_moves(moves)

            row = {
                "Game": game,
                "Initial Colour": colour,
                "Winner": winner,
                "Win Method": win_method,
                **summary
            }

            results.append(row)
            all_moves.extend(moves)

            # Save after every successful game
            save_results(results)

            print(f"Winner: {winner}")

            print(
                f"Average total: "
                f"{summary['Avg Total Time (s)']:.4f}s"
            )

            print(
                f"Average NN: "
                f"{summary['Avg NN Time (s)']:.4f}s "
                f"({summary['NN Time (%)']}%)"
            )

            print(
                f"Average MCTS: "
                f"{summary['Avg MCTS Time (s)']:.4f}s "
                f"({summary['MCTS Time (%)']}%)"
            )

    if not results:
        print("No successful games recorded.")
        return

    # Overall average across every measured move
    overall = {
        "Game": "OVERALL AVERAGE",
        "Initial Colour": "-",
        "Winner": "-",
        "Win Method": "-",
        **summarise_moves(all_moves)
    }

    results.append(overall)
    save_results(results)

    print("\n" + "=" * 50)
    print("OVERALL PERFORMANCE")
    print("=" * 50)

    for key, value in overall.items():
        print(f"{key}: {value}")

    print(f"\nResults saved to: {OUTPUT}")


if __name__ == "__main__":
    main()

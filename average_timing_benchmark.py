
import os
import sys
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "agents" / "Group004"

NUM_GAMES = 10
MIN_GAMES = 5

AGENT = "agents.Group004.agent HexZeroAgent"
OPPONENT = "agents.DefaultAgents.NaiveAgent NaiveAgent"

all_games = []

for game in range(1, NUM_GAMES + 1):

    print(f"Running game {game}/{NUM_GAMES}", flush=True)

    with tempfile.TemporaryDirectory() as tmp:

        timing_file = Path(tmp) / "timing.csv"
        game_log = Path(tmp) / "game.log"

        env = os.environ.copy()
        env["HEX_TIMING_FILE"] = str(timing_file)

        result = subprocess.run(
            [
                sys.executable,
                "Hex.py",
                "-p1", AGENT,
                "-p2", OPPONENT,
                "-p1Name", "HexZero",
                "-p2Name", "Naive",
                "--seed", str(42 + game),
                "-l", str(game_log)
            ],
            cwd=ROOT,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )

        if result.returncode != 0 or not timing_file.exists():
            print(f"Game {game} failed or produced no data.")
            continue

        if not game_log.exists():
            continue

        log = game_log.read_text()

        if not any(
            line.startswith("winner,")
            and line.strip().endswith(",WIN")
            for line in log.splitlines()
        ):
            print(f"Game {game} did not finish normally.")
            continue

        df = pd.read_csv(timing_file)

        if df.empty:
            continue

        df.columns = df.columns.str.strip()

        required = [
            "Turn",
            "Neural Network Time (s)",
            "Exclusive MCTS Time (s)"
        ]

        missing = [
            col for col in required
            if col not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing CSV columns: {missing}. "
                f"Available columns: {df.columns.tolist()}"
            )

        df = df.sort_values("Turn").reset_index(drop=True)

        df["Game"] = game

        df["Total Time (s)"] = (
            df["Neural Network Time (s)"]
            + df["Exclusive MCTS Time (s)"]
        )

        all_games.append(df)

        print(
            f"Game {game} completed: "
            f"{len(df)} measured moves",
            flush=True
        )

        # Preserve collected data after every game
        pd.concat(all_games, ignore_index=True).to_csv(
            OUTPUT / "all_game_timings.csv",
            index=False
        )

if not all_games:
    raise RuntimeError("No valid timing data collected.")

data = pd.concat(all_games, ignore_index=True)

# Average timings for corresponding game turns
averages = data.groupby("Turn").agg(
    Average_NN_Time=("Neural Network Time (s)", "mean"),
    Average_MCTS_Time=("Exclusive MCTS Time (s)", "mean"),
    Average_Total_Time=("Total Time (s)", "mean"),
    NN_Std=("Neural Network Time (s)", "std"),
    MCTS_Std=("Exclusive MCTS Time (s)", "std"),
    Games_Count=("Game", "nunique")
).reset_index()

averages.to_csv(
    OUTPUT / "average_timing_per_move.csv",
    index=False
)

# Only plot turns with sufficient observations
plot_data = averages[
    averages["Games_Count"] >= MIN_GAMES
]

if plot_data.empty:
    raise RuntimeError(
        "Not enough successful games to generate the plot."
    )

turns = plot_data["Turn"]

plt.figure(figsize=(12, 6))

plt.plot(
    turns,
    plot_data["Average_NN_Time"],
    label="Neural Network Inference",
    linewidth=2
)

plt.plot(
    turns,
    plot_data["Average_MCTS_Time"],
    label="Exclusive MCTS",
    linewidth=2
)

plt.plot(
    turns,
    plot_data["Average_Total_Time"],
    label="Total Search Time",
    linestyle="--",
    linewidth=2
)

plt.xlabel("Game Turn")
plt.ylabel("Average Execution Time (seconds)")
plt.title(
    f"Average MCTS and Neural Network Execution Time "
    f"Across {len(all_games)} Games"
)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT / "average_execution_time_per_move.png",
    dpi=300
)

plt.close()

print(f"\nSuccessful games: {len(all_games)}/{NUM_GAMES}")
print(f"Results saved to: {OUTPUT}")

# Overall numerical timing summary
avg_nn = data["Neural Network Time (s)"].mean()
avg_mcts = data["Exclusive MCTS Time (s)"].mean()
avg_total = avg_nn + avg_mcts

nn_percentage = 100 * avg_nn / avg_total
mcts_percentage = 100 * avg_mcts / avg_total

summary = (
    f"\n===== BENCHMARK SUMMARY =====\n"
    f"Games completed: {data['Game'].nunique()}\n"
    f"Total searches recorded: {len(data)}\n\n"
    f"Average NN inference time: {avg_nn:.4f} s\n"
    f"Average exclusive MCTS time: {avg_mcts:.4f} s\n"
    f"Average total search time: {avg_total:.4f} s\n\n"
    f"Neural network contribution: {nn_percentage:.2f}%\n"
    f"Exclusive MCTS contribution: {mcts_percentage:.2f}%\n\n"
    f"NN standard deviation: "
    f"{data['Neural Network Time (s)'].std():.4f} s\n"
    f"MCTS standard deviation: "
    f"{data['Exclusive MCTS Time (s)'].std():.4f} s\n"
    f"Average NN calls per search: "
    f"{data['Neural Network Calls'].mean():.2f}\n"
    f"=============================\n"
)

print(summary)

(OUTPUT / "timing_summary.txt").write_text(summary)
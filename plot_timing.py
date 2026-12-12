
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent

FILE = ROOT / "agents/Group004/turn_timing_temp.csv"
OUTPUT = ROOT / "agents/Group004"

df = pd.read_csv(FILE)
df = df.sort_values("Turn")

print("Available columns:", df.columns.tolist())

turns = df["Turn"]
nn_time = df["Neural Network Time (s)"]
mcts_time = df["Exclusive MCTS Time (s)"]
total_time = nn_time + mcts_time

# Graph 1: Execution time per turn
plt.figure(figsize=(12, 6))

plt.plot(turns, nn_time, label="Neural Network Inference")
plt.plot(turns, mcts_time, label="Exclusive MCTS")
plt.plot(turns, total_time, label="Total Search Time",
         linestyle="--")

plt.xlabel("Game Turn")
plt.ylabel("Execution Time (seconds)")
plt.title("MCTS and Neural Network Execution Time Across Game Turns")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(OUTPUT / "execution_time_per_turn.png", dpi=300)
plt.close()

# Graph 2: Relative computational cost
nn_percentage = 100 * nn_time / total_time
mcts_percentage = 100 * mcts_time / total_time

plt.figure(figsize=(12, 6))

plt.stackplot(
    turns,
    nn_percentage,
    mcts_percentage,
    labels=["Neural Network Inference", "Exclusive MCTS"],
    alpha=0.8
)

plt.xlabel("Game Turn")
plt.ylabel("Percentage of Search Time (%)")
plt.title("Distribution of Computational Cost Across Game Turns")
plt.ylim(0, 100)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(OUTPUT / "computational_cost_per_turn.png", dpi=300)
plt.close()

# Summary
print(f"\nMeasured moves: {len(df)}")
print(f"Average NN time: {nn_time.mean():.4f}s")
print(f"Average MCTS time: {mcts_time.mean():.4f}s")
print(f"Average total time: {total_time.mean():.4f}s")

print(f"Overall NN share: "
      f"{100 * nn_time.sum() / total_time.sum():.2f}%")

print(f"Overall MCTS share: "
      f"{100 * mcts_time.sum() / total_time.sum():.2f}%")

print(f"\nGraphs saved to: {OUTPUT}")

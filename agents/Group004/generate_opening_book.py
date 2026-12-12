
import torch
import json

from pathlib import Path
from types import SimpleNamespace

from agents.Group004.game_state import Hex
from agents.Group004.net import HexNet
from agents.Group004.mcts_new import run_mcts
from src.Colour import Colour

ROOT = Path(__file__).resolve().parent

WEIGHTS = ROOT.parent.parent / "runs" / "11x11_main" / "best.pt"
OUTPUT = ROOT / "opening_book_win_rate.json"

SIMULATIONS = 10000
NUM_OPENING_MOVES = 5
SWAP_THRESHOLD = 0.0


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    ckpt = torch.load(
        WEIGHTS,
        map_location="cpu",
        weights_only=True
    )

    nnet = HexNet(**ckpt["config"])
    nnet.load_state_dict(ckpt["net"])
    nnet.to(device)
    nnet.eval()

    cfg = SimpleNamespace(
        num_simulations=SIMULATIONS
    )

    results = []

    for r in range(11):
        for c in range(11):

            game = Hex()
            game.current_player = Colour.RED

            # Simulate P1's opening move
            game.make_move((r, c))

            # Evaluate normal continuation without swapping
            game.swap_available = False

            _, root = run_mcts(
                cfg,
                game,
                nnet,
                training=False
            )

            # Root stores value from the previous
            # player's perspective in our MCTS.
            p2_value = -float(root.value())

            swap_value = -p2_value

            should_swap = p2_value < SWAP_THRESHOLD

            # P2 chooses whichever option is better.
            # P1 receives the opposite value.
            p1_value = -max(p2_value, swap_value)

            result = {
                "move": [r, c],
                "p2_continue_value": p2_value,
                "p2_swap_value": swap_value,
                "p1_worst_case_value": p1_value,
                "should_swap": should_swap
            }

            results.append(result)

            print(
                f"Position ({r}, {c}) | "
                f"P2 value: {p2_value:.4f} | "
                f"Swap: {should_swap} | "
                f"Completed: {len(results)}/121",
                flush=True
            )

    # Rank P1 openings by worst-case outcome
    ranked = sorted(
        results,
        key=lambda x: x["p1_worst_case_value"],
        reverse=True
    )

    opening_moves = [
        entry["move"]
        for entry in ranked[:NUM_OPENING_MOVES]
    ]

    swap_positions = [
        entry["move"]
        for entry in results
        if entry["should_swap"]
    ]

    book = {
        "opening_moves": opening_moves,
        "swap_positions": swap_positions,
        "evaluations": results
    }

    with open(OUTPUT, "w") as f:
        json.dump(book, f, indent=2)

    print("\nBest opening moves:")
    print(opening_moves)

    print("\nSwap positions:")
    print(swap_positions)

    print(f"\nOpening book saved to {OUTPUT}")


if __name__ == "__main__":
    main()

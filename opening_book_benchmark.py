
import csv
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path


# ============================================================
# Configuration
# ============================================================

ROOT = Path(__file__).resolve().parent
AGENTS = ROOT / "agents"

SOURCE = AGENTS / "Group004"

ORIGINAL_AGENT = AGENTS / "Group004OriginalBook"
WIN_RATE_AGENT = AGENTS / "Group004WinRateBook"

ORIGINAL_BOOK = SOURCE / "opening_book.json"
WIN_RATE_BOOK = SOURCE / "opening_book_win_rate.json"

GAMES_PER_COLOUR = 10

RESULTS_DIR = ROOT / "opening_book_benchmark_results"
RESULTS_CSV = RESULTS_DIR / "results.csv"
SUMMARY_FILE = RESULTS_DIR / "summary.txt"

# Adjust these patterns if Hex.py reports winners differently.
WINNER_PATTERNS = [
    r"Winner\s*:\s*(.+)",
    r"(.+?)\s+has won\b",
    r"(.+?)\s+wins\b",
]


# ============================================================
# Prepare identical agents with different opening books
# ============================================================

def prepare_agent(destination, opening_book):

    if destination.exists():
        raise FileExistsError(
            f"{destination} already exists. "
            "Remove the old benchmark copy first."
        )

    shutil.copytree(
        SOURCE,
        destination,
        ignore=shutil.ignore_patterns(
            "__pycache__",
            "*.pyc",
            "*progress.json",
        ),
    )

    shutil.copy2(
        opening_book,
        destination / "opening_book.json"
    )

    # Redirect absolute Group004 references to the copied package.
    # Relative imports continue to work normally.
    for path in destination.rglob("*.py"):
        content = path.read_text(encoding="utf-8")

        content = content.replace(
            "Group004",
            destination.name
        )

        path.write_text(content, encoding="utf-8")

    print(f"Prepared {destination.name}")


def validate_book(path):

    with path.open(encoding="utf-8") as f:
        book = json.load(f)

    for key in ("opening_moves", "swap_positions"):
        if key not in book:
            raise ValueError(f"{path} is missing {key}")

    if not book["opening_moves"]:
        raise ValueError(f"{path} has no opening moves")

    print(
        f"{path.name}: "
        f"{len(book['opening_moves'])} opening moves, "
        f"{len(book['swap_positions'])} swap positions"
    )


# ============================================================
# Extract the winning agent
# ============================================================
def extract_winner(output, win_rate_colour):

    matches = re.findall(
        r"^winner\s*,\s*(Red|Blue)\s*,\s*WIN\s*$",
        output,
        re.IGNORECASE | re.MULTILINE
    )

    if not matches:
        return "unknown"

    winner_colour = matches[-1].upper()

    if winner_colour == win_rate_colour.upper():
        return "win_rate"

    return "original"
# ============================================================
# Run an individual game
# ============================================================

def run_game(game_id, win_rate_colour):

    if win_rate_colour == "RED":

        red = WIN_RATE_AGENT.name
        blue = ORIGINAL_AGENT.name

    else:

        red = ORIGINAL_AGENT.name
        blue = WIN_RATE_AGENT.name

    command = [
        sys.executable,
        "Hex.py",
        "-p1",
        f"agents.{red}.agent HexZeroAgent",
        "-p2",
        f"agents.{blue}.agent HexZeroAgent",
    ]

    print("\n" + "=" * 60)
    print(f"Game {game_id}/{GAMES_PER_COLOUR * 2}")
    print(f"Red:  {red}")
    print(f"Blue: {blue}")
    print("=" * 60)

    log_path = RESULTS_DIR / f"game_{game_id:02d}.log"

    start = time.perf_counter()

    with log_path.open("w", encoding="utf-8") as log:

        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()

            return_code = process.wait()

        except KeyboardInterrupt:
            process.terminate()
            process.wait()
            raise

    duration = time.perf_counter() - start

    output = log_path.read_text(
        encoding="utf-8",
        errors="replace",
    )
    winner = (
        extract_winner(output, win_rate_colour)
        if return_code == 0
        else "error"
    )

    result = {
        "game": game_id,
        "win_rate_starting_colour": win_rate_colour,
        "red_agent": red,
        "blue_agent": blue,
        "winner": winner,
        "duration_seconds": round(duration, 2),
        "return_code": return_code,
        "log_file": log_path.name,
    }

    print(f"\nWinner: {winner}")
    print(f"Duration: {duration:.2f} seconds")

    return result


# ============================================================
# Results and summary
# ============================================================

def save_result(result):

    write_header = not RESULTS_CSV.exists()

    with RESULTS_CSV.open(
        "a",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(result.keys())
        )

        if write_header:
            writer.writeheader()

        writer.writerow(result)


def generate_summary():

    with RESULTS_CSV.open(encoding="utf-8") as f:
        results = list(csv.DictReader(f))

    lines = [
        "=" * 60,
        "OPENING BOOK BENCHMARK",
        "=" * 60,
        f"Games attempted: {len(results)}",
        "",
    ]

    for colour in ("RED", "BLUE", "OVERALL"):

        subset = [
            r for r in results
            if colour == "OVERALL"
            or r["win_rate_starting_colour"] == colour
        ]

        win_rate_wins = sum(
            r["winner"] == "win_rate" for r in subset
        )

        original_wins = sum(
            r["winner"] == "original" for r in subset
        )

        valid = win_rate_wins + original_wins
        unresolved = len(subset) - valid

        lines.extend([
            f"--- {colour} ---",
            f"Valid games: {valid}",
            f"Win-rate book wins: {win_rate_wins}",
            f"Original book wins: {original_wins}",
            f"Unresolved games: {unresolved}",
        ])

        if valid:
            lines.extend([
                f"Win-rate book win rate: "
                f"{100 * win_rate_wins / valid:.1f}%",

                f"Original book win rate: "
                f"{100 * original_wins / valid:.1f}%",
            ])

        lines.append("")

    total_time = sum(
        float(r["duration_seconds"])
        for r in results
    )

    lines.append(
        f"Total execution time: {total_time / 60:.2f} minutes"
    )

    summary = "\n".join(lines)

    SUMMARY_FILE.write_text(summary, encoding="utf-8")

    print("\n" + summary)


# ============================================================
# Main benchmark
# ============================================================

def main():

    RESULTS_DIR.mkdir(exist_ok=True)

    if RESULTS_CSV.exists():
        raise FileExistsError(
            "Previous results exist. Rename or move "
            "opening_book_benchmark_results before running again."
        )

    validate_book(ORIGINAL_BOOK)
    validate_book(WIN_RATE_BOOK)

    created = []

    try:

        for destination, book in [
            (ORIGINAL_AGENT, ORIGINAL_BOOK),
            (WIN_RATE_AGENT, WIN_RATE_BOOK),
        ]:

            if destination.exists():
                raise FileExistsError(destination)

            created.append(destination)
            prepare_agent(destination, book)

        game_id = 0

        # Alternate starting colours to reduce order effects.
        for round_number in range(GAMES_PER_COLOUR):

            for colour in ("RED", "BLUE"):

                game_id += 1

                result = run_game(game_id, colour)

                save_result(result)
                generate_summary()

                if result["winner"] in ("unknown", "error"):
                    raise RuntimeError(
                        f"Game {game_id} could not be scored. "
                        f"Inspect {result['log_file']} before "
                        "continuing the benchmark."
                    )

    finally:

        # Remove only benchmark copies created by this run.
        for destination in created:

            if destination.exists():
                shutil.rmtree(destination)

        print("\nTemporary benchmark agents removed.")
        print(f"Results saved in: {RESULTS_DIR}")


if __name__ == "__main__":
    main()

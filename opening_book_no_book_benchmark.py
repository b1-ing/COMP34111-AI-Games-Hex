"""Compare both Group004 opening books against a no-book Group004 baseline."""
import csv
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AGENTS = ROOT / 'agents'
SOURCE = AGENTS / 'Group004'
BOOKS = {
    'win_rate': SOURCE / 'opening_book_win_rate.json',
    'original': SOURCE / 'opening_book.json',
}
GAMES_PER_COLOUR = 10
NO_BOOK_SWAP_THRESHOLD = 0.0  # Swap when Blue's predicted value is below this.
BASE_SEED = 20261215
RESULTS_DIR = ROOT / 'opening_book_no_book_swap_benchmark_results'
RESULTS_CSV = RESULTS_DIR / 'results.csv'
SUMMARY_FILE = RESULTS_DIR / 'summary.txt'


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f'Expected exactly one occurrence of {old!r}; check current agent.py')
    return text.replace(old, new, 1)


def validate_book(path):
    book = json.loads(path.read_text(encoding='utf-8'))
    if not book['opening_moves']:
        raise ValueError(f'{path}: no opening moves')
    for key in ('opening_moves', 'swap_positions'):
        for move in book[key]:
            if len(move) != 2 or any(type(x) is not int or not 0 <= x < 11 for x in move):
                raise ValueError(f'{path}: invalid {key} entry {move!r}')
    print(f'{path.name}: {len(book["opening_moves"])} openings, {len(book["swap_positions"])} swaps')


def prepare_agents(package):
    """Temporary agent copies; reuse original search, net, tactics and weights."""
    (package / '__init__.py').touch()
    source = (SOURCE / 'agent.py').read_text(encoding='utf-8')
    source = replace_once(source,
        'WEIGHTS = os.path.join(os.path.dirname(__file__), "weights", "best.pt")',
        f'WEIGHTS = {str(SOURCE / "weights" / "best.pt")!r}')
    # Disable the decorator regardless of the configured profiling mode.
    source = replace_once(source,
        '@profile_move(mode=PROFILING_MODE if ENABLE_TIMING else "OFF")',
        '@profile_move(mode="OFF")')
    for label, book in BOOKS.items():
        # Each variant has its own inference/book module and cache. MCTS still
        # uses the unchanged original inference implementation for predictions.
        folder = package / label
        folder.mkdir()
        (folder / '__init__.py').touch()
        (folder / 'opening_book.json').write_bytes(book.read_bytes())
        (folder / 'inference.py').write_bytes((SOURCE / 'inference.py').read_bytes())
        code = replace_once(source, 'from agents.Group004.inference import (',
                            'from .inference import (')
        (folder / 'agent.py').write_text(code, encoding='utf-8')
    # No precomputed opening; retain the legal swap option using live NN value.
    baseline = replace_once(source, 'if turn == 1:', 'if False and turn == 1:')
    baseline = replace_once(
        baseline,
        'if should_swap_opening(game):',
        '_, values = predict_batch([game], self.nnet)\n'
        f'            if float(values[0]) < {NO_BOOK_SWAP_THRESHOLD!r}:'
    )
    (package / 'no_book.py').write_text(baseline, encoding='utf-8')
    for path in package.rglob('*.py'):
        compile(path.read_text(encoding='utf-8'), str(path), 'exec')


def parse_result(output, return_code):
    matches = re.findall(r'^winner\s*,\s*(Book|NoBook)\s*,\s*([A-Z_]+)\s*$',
                         output, re.MULTILINE | re.IGNORECASE)
    if not matches:
        return 'unresolved', '', 'MISSING_RESULT' if return_code == 0 else 'PROCESS_ERROR'
    name, method = matches[-1]
    winner = 'book' if name.lower() == 'book' else 'no_book'
    return (winner if return_code == 0 and method.upper() == 'WIN' else 'unresolved',
            winner, method.upper())


def run_game(package, game_id, book, colour, seed):
    prefix = f'agents.{package.name}'
    book_spec = f'{prefix}.{book}.agent HexZeroAgent'
    baseline_spec = f'{prefix}.no_book HexZeroAgent'
    red, blue = ((book_spec, baseline_spec) if colour == 'RED'
                 else (baseline_spec, book_spec))
    red_name, blue_name = ('Book', 'NoBook') if colour == 'RED' else ('NoBook', 'Book')
    command = [sys.executable, 'Hex.py', '-p1', red, '-p2', blue,
               '-p1Name', red_name, '-p2Name', blue_name, '--seed', str(seed)]
    log_path = RESULTS_DIR / f'game_{game_id:02d}_{book}_{colour.lower()}.log'
    print(f'\nGame {game_id}/{4 * GAMES_PER_COLOUR}: {book} vs no_book; book starts {colour}; seed {seed}', flush=True)
    start = time.perf_counter()
    with log_path.open('w', encoding='utf-8') as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                                   errors='replace', bufsize=1)
        try:
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            return_code = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
    output = log_path.read_text(encoding='utf-8')
    winner, engine_winner, method = parse_result(output, return_code)
    return dict(game=game_id, book=book, book_starting_colour=colour, seed=seed,
                red_agent=red_name, blue_agent=blue_name, winner=winner,
                engine_winner=engine_winner, win_method=method,
                duration_seconds=round(time.perf_counter()-start, 2),
                return_code=return_code, log_file=log_path.name)


def save_result(result):
    header = not RESULTS_CSV.exists()
    with RESULTS_CSV.open('a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(result))
        if header:
            writer.writeheader()
        writer.writerow(result)


def generate_summary():
    with RESULTS_CSV.open(encoding='utf-8') as f:
        results = list(csv.DictReader(f))
    lines = ['OPENING BOOK VS NO BOOK BENCHMARK', '=' * 60,
             f'Games attempted: {len(results)}/{4 * GAMES_PER_COLOUR}',
             'Baseline: normal tactical search/MCTS from turn 1; live NN swap decision.',
             f'No-book swap threshold (Blue value): {NO_BOOK_SWAP_THRESHOLD}', '']
    for book in BOOKS:
        lines += [f'=== {book.upper()} BOOK VS NO BOOK ===']
        for colour in ('RED', 'BLUE', 'OVERALL'):
            rows = [r for r in results if r['book'] == book and
                    (colour == 'OVERALL' or r['book_starting_colour'] == colour)]
            wins = sum(r['winner'] == 'book' for r in rows)
            losses = sum(r['winner'] == 'no_book' for r in rows)
            valid = wins + losses
            lines += [f'--- {colour} ---', f'Valid games: {valid}',
                      f'Book wins: {wins}', f'No-book wins: {losses}',
                      f'Unresolved games: {len(rows)-valid}']
            if valid:
                lines += [f'Book win rate: {100*wins/valid:.1f}%',
                          f'No-book win rate: {100*losses/valid:.1f}%']
            lines.append('')
    lines += [f'Total execution time: {sum(float(r["duration_seconds"]) for r in results)/60:.2f} minutes']
    summary = '\n'.join(lines)
    SUMMARY_FILE.write_text(summary + '\n', encoding='utf-8')
    print('\n' + summary, flush=True)


def main():
    for path in BOOKS.values():
        validate_book(path)
    if not (SOURCE / 'weights' / 'best.pt').is_file():
        raise FileNotFoundError(SOURCE / 'weights' / 'best.pt')
    RESULTS_DIR.mkdir(exist_ok=False)
    # A unique importable package; cleanup cannot remove existing agents.
    with tempfile.TemporaryDirectory(prefix='Group004BookBench_', dir=AGENTS) as temp:
        package = Path(temp)
        prepare_agents(package)
        game_id = 0
        for round_number in range(GAMES_PER_COLOUR):
            for colour_index, colour in enumerate(('RED', 'BLUE')):
                seed = BASE_SEED + 2 * round_number + colour_index
                # Alternate book order and match seeds across comparisons.
                order = list(BOOKS) if (round_number + colour_index) % 2 == 0 else list(reversed(BOOKS))
                for book in order:
                    game_id += 1
                    result = run_game(package, game_id, book, colour, seed)
                    save_result(result)
                    generate_summary()
                    if result['winner'] == 'unresolved':
                        raise RuntimeError(f'Game {game_id} not scored ({result["win_method"]}); inspect {result["log_file"]}')
    print(f'\nResults saved in: {RESULTS_DIR}')


if __name__ == '__main__':
    main()

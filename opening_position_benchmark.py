"""Evaluate fixed openings against Group004 under three swap policies."""
import csv
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'agents' / 'Group004'
OPENINGS = [(2, 4), (2, 7), (0, 10), (3, 1), (1, 8)]
POLICIES = ('forced_swap', 'forced_no_swap', 'free_swap')
GAMES_PER_CONDITION = 20
BASE_SEED = 20261215
SWAP_THRESHOLD = 0.0
ANSI = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
MOVE = re.compile(r'^(\d+),([^,]+),(RED|BLUE)(SWAP\(\)|\(x=(\d+),\s*y=(\d+)\)),\d+\s*$', re.M)
WINNER = re.compile(r'^winner\s*,\s*(Book|NoBook)\s*,\s*([A-Z_]+)\s*$', re.M | re.I)


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f'Expected one occurrence of {old!r} in agent.py')
    return text.replace(old, new, 1)


def prepare_agents(package):
    (package / '__init__.py').touch()
    source = (SOURCE / 'agent.py').read_text(encoding='utf-8')
    source = replace_once(source,
        'WEIGHTS = os.path.join(os.path.dirname(__file__), "weights", "best.pt")',
        f'WEIGHTS = {str(SOURCE / "weights" / "best.pt")!r}')
    source = replace_once(source,
        '@profile_move(mode=PROFILING_MODE if ENABLE_TIMING else "OFF")',
        '@profile_move(mode="OFF")')
    variants = {}
    for r, c in OPENINGS:
        variants[f'opening_{r}_{c}'] = replace_once(source,
            'return Move(*get_opening_move())', f'return Move({r}, {c})')
    baseline = replace_once(source, 'if turn == 1:', 'if False and turn == 1:')
    for policy, expression in [('forced_swap', 'True'), ('forced_no_swap', 'False'),
                               ('free_swap', f'float(predict_batch([game], self.nnet)[1][0]) < {SWAP_THRESHOLD!r}')]:
        variants[policy] = replace_once(baseline, 'if should_swap_opening(game):', f'if {expression}:')
    for name, code in variants.items():
        path = package / f'{name}.py'
        compile(code, str(path), 'exec')
        path.write_text(code, encoding='utf-8')


def parse_game(text, return_code, opening, policy):
    text = ANSI.sub('', text)
    moves = MOVE.findall(text)
    winners = WINNER.findall(text)
    if return_code or len(winners) != 1 or winners[0][1].upper() != 'WIN':
        raise ValueError(f'Unresolved game: returncode={return_code}, winners={winners}')
    first = [m for m in moves if m[0] == '1']
    second = [m for m in moves if m[0] == '2']
    if len(first) != 1 or len(second) != 1:
        raise ValueError('Expected exactly one accepted turn 1 and turn 2')
    if first[0][1:3] != ('Book', 'RED') or tuple(map(int, first[0][4:6])) != opening:
        raise ValueError(f'Unexpected opening: {first[0]}')
    swapped = second[0][3] == 'SWAP()'
    if policy != 'free_swap' and swapped != (policy == 'forced_swap'):
        raise ValueError(f'Swap condition violated: {policy}, swapped={swapped}')
    # Identity, not final colour, decides the winner after a swap.
    won = winners[0][0].lower() == 'book'
    # Ignore timings and seed when detecting repeated trajectories.
    trajectory = ';'.join(f'{m[2]}{m[3]}' for m in moves)
    return won, swapped, trajectory


def save_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(results, directory):
    groups = defaultdict(list)
    for row in results:
        groups[(row['opening'], row['policy'])].append(row)
    summary = []
    rankings = []
    for opening in OPENINGS:
        rates = {}
        for policy in POLICIES:
            rows = groups[(str(opening), policy)]
            valid = [r for r in rows if r['outcome'] in ('WIN', 'LOSS')]
            wins = sum(r['outcome'] == 'WIN' for r in valid)
            rate = 100 * wins / len(valid) if valid else None
            if len(valid) == GAMES_PER_CONDITION:
                rates[policy] = rate
            summary.append(dict(opening=str(opening), policy=policy, attempted=len(rows),
                valid=len(valid), wins=wins, losses=len(valid)-wins, unresolved=len(rows)-len(valid),
                win_percent=round(rate, 2) if rate is not None else '',
                swaps=sum(r['swapped'] is True for r in valid),
                unique_trajectories=len({r['trajectory'] for r in valid})))
        if all(p in rates for p in POLICIES[:2]):
            rankings.append(dict(opening=str(opening), forced_swap_percent=rates['forced_swap'],
                forced_no_swap_percent=rates['forced_no_swap'],
                worst_case_percent=min(rates['forced_swap'], rates['forced_no_swap']),
                free_swap_percent=rates.get('free_swap', '')))
    rankings.sort(key=lambda r: -r['worst_case_percent'])
    save_csv(directory / 'opening_summary.csv', summary)
    save_csv(directory / 'opening_ranking.csv', rankings)
    lines = ['Opening benchmark — win rates by starting agent identity',
             'Unique trajectories are diagnostic, not proof of independence.', '']
    for row in summary:
        lines.append(f"{row['opening']:10} {row['policy']:15} {row['wins']}/{row['valid']} wins; "
                     f"rate={row['win_percent']}%; swaps={row['swaps']}; unique={row['unique_trajectories']}")
    lines.append('\nRanking (complete forced conditions only):')
    for row in rankings:
        lines.append(f"{row['opening']}: worst-case {row['worst_case_percent']:.1f}%; free swap {row['free_swap_percent']}%")
    (directory / 'summary.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    if not (SOURCE / 'weights' / 'best.pt').is_file():
        raise FileNotFoundError(SOURCE / 'weights' / 'best.pt')
    directory = ROOT / 'opening_position_benchmark_results' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    directory.mkdir(parents=True)
    results = []
    total = len(OPENINGS)*len(POLICIES)*GAMES_PER_CONDITION
    with tempfile.TemporaryDirectory(prefix='Group004OpeningBench_', dir=ROOT/'agents') as temp:
        package = Path(temp)
        prepare_agents(package)
        for repeat in range(GAMES_PER_CONDITION):
            # Paired seeds across positions and policies; rotate order each round.
            seed = BASE_SEED + repeat
            conditions = [(o, p) for o in OPENINGS for p in POLICIES]
            offset = repeat % len(conditions)
            for opening, policy in conditions[offset:] + conditions[:offset]:
                number = len(results)+1
                r,c = opening
                prefix = f'agents.{package.name}'
                command = [sys.executable, 'Hex.py', '-p1', f'{prefix}.opening_{r}_{c} HexZeroAgent',
                           '-p2', f'{prefix}.{policy} HexZeroAgent', '-p1Name', 'Book',
                           '-p2Name', 'NoBook', '--seed', str(seed)]
                log = directory / f'{number:03d}_{r}_{c}_{policy}.log'
                print(f'[{number}/{total}] {opening} {policy} seed={seed}', flush=True)
                with log.open('w', encoding='utf-8') as f:
                    proc = subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
                row = dict(game=number, opening=str(opening), policy=policy, seed=seed,
                           outcome='UNRESOLVED', swapped='', trajectory='', log_file=log.name, error='')
                try:
                    won, swapped, trajectory = parse_game(log.read_text(encoding='utf-8', errors='replace'), proc.returncode, opening, policy)
                    row.update(outcome='WIN' if won else 'LOSS', swapped=swapped, trajectory=trajectory)
                except ValueError as exc:
                    row['error'] = str(exc)
                results.append(row)
                save_csv(directory/'results.csv', results)
                summarize(results, directory)
                print(f"  {row['outcome']} swap={row['swapped']}", flush=True)
                if row['error']:
                    raise RuntimeError(f"{row['error']}; inspect {log}")
    print((directory/'summary.txt').read_text(encoding='utf-8'))
    print(f'Results: {directory}')


if __name__ == '__main__':
    main()

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'opening_book_no_book_swap_benchmark_results'
BOOK = ROOT / 'agents/Group004/opening_book_win_rate.json'
ANSI = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
# Engine writes accepted moves as turn,player,colour+move,time.
FIRST = re.compile(r'^1,Book,RED\(x=(\d+),\s*y=(\d+)\),\d+\s*$', re.M)
SECOND = re.compile(r'^2,([^,]+),(?:RED|BLUE)(SWAP\(\)|\(x=\d+,\s*y=\d+\)),\d+\s*$', re.M)
WINNER = re.compile(r'^winner,(Book|NoBook),WIN\s*$', re.M | re.I)


def analyse():
    openings = [tuple(m) for m in json.loads(BOOK.read_text())['opening_moves']]
    grouped = defaultdict(list)
    details = []
    with (RESULTS / 'results.csv').open(newline='', encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f)
                if r['book'] == 'win_rate' and r['book_starting_colour'] == 'RED']
    if not rows:
        raise ValueError('No win-rate book starting-Red games found')
    if len({r['game'] for r in rows}) != len(rows):
        raise ValueError('Duplicate game IDs in results.csv')
    for r in rows:
        if r['winner'] not in ('book', 'no_book') or r['win_method'] != 'WIN' or r['return_code'] != '0':
            print(f"Excluded game {r['game']}: {r['win_method']}")
            continue
        path = RESULTS / r['log_file']
        text = ANSI.sub('', path.read_text(encoding='utf-8'))
        first, second, winner = FIRST.findall(text), SECOND.findall(text), WINNER.findall(text)
        if len(first) != 1 or len(second) != 1 or len(winner) != 1:
            raise ValueError(f'{path}: expected one accepted opening, turn-two move and winner; got {len(first)}, {len(second)}, {len(winner)}')
        move = tuple(map(int, first[0]))
        if move not in openings:
            raise ValueError(f'{path}: opening {move} not in current win-rate book')
        swapped = second[0][1] == 'SWAP()'
        # After swap the engine's accepted-move record names Book (now Blue),
        # not NoBook who actually requested the swap. Use the move itself.
        won = winner[0].lower() == 'book'
        if won != (r['winner'] == 'book'):
            raise ValueError(f'{path}: winner disagrees with results.csv')
        entry = dict(game=r['game'], seed=r['seed'], opening=str(move),
                     swapped=swapped, book_final_colour='BLUE' if swapped else 'RED',
                     outcome='WIN' if won else 'LOSS', log_file=r['log_file'])
        details.append(entry)
        grouped[move].append(entry)
    print(f'Win-rate book starting Red: {len(details)} valid games')
    print(f"{'Opening':<12} {'Games':>5} {'Wins':>5} {'Losses':>6} {'Win %':>8} {'Swaps':>6} {'Swap W/L':>10} {'No swap W/L':>12}")
    summary = []
    for move in openings:
        games = grouped[move]
        wins = sum(g['outcome'] == 'WIN' for g in games)
        sw = [g for g in games if g['swapped']]
        ns = [g for g in games if not g['swapped']]
        def wl(items):
            w = sum(g['outcome'] == 'WIN' for g in items)
            return f'{w}/{len(items)-w}'
        rate = f'{100*wins/len(games):.1f}' if games else 'N/A'
        print(f'{str(move):<12} {len(games):>5} {wins:>5} {len(games)-wins:>6} {rate:>8} {len(sw):>6} {wl(sw):>10} {wl(ns):>12}')
        summary.append(dict(opening=str(move), games=len(games), wins=wins, losses=len(games)-wins,
                            win_percent=rate, swaps=len(sw), swap_wins_losses=wl(sw), no_swap_wins_losses=wl(ns)))
    for name, data in [('win_rate_red_opening_games.csv', details), ('win_rate_red_opening_summary.csv', summary)]:
        if data:
            with (RESULTS / name).open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)


if __name__ == '__main__':
    analyse()

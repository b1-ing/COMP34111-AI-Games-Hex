import argparse
import hashlib
import json
import math
import random
import time
from collections import deque
from pathlib import Path

import torch

from agents.Group004.game_state import Hex
from agents.Group004.net import HexNet
from agents.Group004.inference import predict_batch
from agents.Group004.mcts_new import Node, select_leaf, expand, backpropagate
from src.Colour import Colour

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT.parent.parent / 'runs' / '11x11_main' / 'best.pt'
OUTPUT = ROOT / 'opening_book_win_rate.json'
PROGRESS = ROOT / 'opening_book_win_rate_progress.json'
SIZE = 11
SEED = 42001
EARLY_SAMPLE_MOVES = 6
NUM_OPENING_MOVES = 5
ALL_POSITIONS = [(r, c) for r in range(SIZE) for c in range(SIZE)]


def rotate_move(move):
    return (SIZE - 1 - move[0], SIZE - 1 - move[1])


def canonical_move(move):
    return min(move, rotate_move(move))


# One representative per 180-degree rotational equivalence class.
POSITIONS = [move for move in ALL_POSITIONS if move == canonical_move(move)]


def save_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    tmp.replace(path)


def position_key(move):
    return f'{move[0]},{move[1]}'


def wilson(wins, n):
    if not n:
        return [0.0, 1.0]
    p = wins / n
    z = 1.959963984540054
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [max(0.0, centre - radius), min(1.0, centre + radius)]


def new_slot(move, stage, index):
    game = Hex(SIZE)
    game.current_player = Colour.RED
    game.make_move(move)
    game.swap_available = False
    assert game.current_player == Colour.BLUE, 'Expected Blue after forced Red opening'
    seed = SEED + stage * 10_000_000 + (move[0] * SIZE + move[1]) * 10_000 + index
    return {'move': move, 'index': index, 'game': game, 'root': Node(0),
            'continuation': 0, 'rng': random.Random(seed)}


def choose_action(slot):
    children = slot['root'].children
    actions = list(children)
    visits = [children[a].visit_count for a in actions]
    if not visits or sum(visits) <= 0:
        raise RuntimeError('Search finished without any visited children')
    if slot['continuation'] < EARLY_SAMPLE_MOVES:
        return slot['rng'].choices(actions, weights=visits, k=1)[0]
    return actions[visits.index(max(visits))]


def run_stage(stage, moves, target_games, simulations, parallel, nnet, progress):
    records = progress['stages'][str(stage)]
    jobs = deque()
    # Interleave openings instead of evaluating all games for one opening first.
    for index in range(target_games):
        for move in moves:
            if str(index) not in records.get(position_key(move), {}):
                jobs.append((move, index))
    remaining = len(jobs)
    print(f'Stage {stage}: {remaining} remaining games, {simulations} simulations, {parallel} active games', flush=True)
    active = []
    completed = 0
    start = time.perf_counter()
    while jobs or active:
        while jobs and len(active) < parallel:
            move, index = jobs.popleft()
            active.append(new_slot(move, stage, index))

        pending = []
        for slot in active:
            root = slot['root']
            if root.expanded() and root.visit_count >= simulations:
                continue
            leaf = select_leaf(root, slot['game'])
            if leaf is not None:
                path, scratch = leaf
                pending.append((slot, path, scratch))
            # select_leaf already backpropagates terminal outcomes.

        if pending:
            policies, values = predict_batch([scratch for _, _, scratch in pending], nnet)
            for (slot, path, scratch), policy, value in zip(pending, policies, values):
                leaf = path[-1]
                expand(leaf, scratch, policy)
                # Match run_mcts: initial root expansion is not a simulation.
                if leaf is not slot['root']:
                    backpropagate(path, -float(value))

        for slot in list(active):
            root = slot['root']
            if not root.expanded() or root.visit_count < simulations:
                continue
            action = choose_action(slot)
            game = slot['game']
            game.make_move(action)
            slot['continuation'] += 1
            if game.winner is None:
                # Retain inherited search visits, as in training self-play.
                slot['root'] = root.children[action]
                continue

            if game.winner not in (Colour.RED, Colour.BLUE):
                raise RuntimeError(f'Unexpected winner: {game.winner}')
            records.setdefault(position_key(slot['move']), {})[str(slot['index'])] = {
                'red_win': int(game.winner == Colour.RED),
                'moves': slot['continuation'] + 1,
            }
            save_json(PROGRESS, progress)
            active.remove(slot)
            completed += 1
            elapsed = time.perf_counter() - start
            if completed == 1 or completed % 10 == 0 or completed == remaining:
                print(f'Stage {stage}: {completed}/{remaining} new games | '
                      f'{completed * 3600 / max(elapsed, 1e-9):.1f} games/hour', flush=True)


def summarise(records, move, sims):
    games = list(records.get(position_key(move), {}).values())
    n = len(games)
    if not n:
        return None
    wins = sum(g['red_win'] for g in games)
    p = wins / n
    lo, hi = wilson(wins, n)
    return {'games': n, 'simulations': sims, 'red_wins': wins,
            'blue_wins': n - wins, 'red_win_rate': p, 'blue_win_rate': 1 - p,
            'red_win_rate_95pct_wilson': [lo, hi],
            'p1_worst_case_win_rate': min(p, 1 - p),
            'swap_uncertain': lo <= 0.5 <= hi}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=Path, default=WEIGHTS)
    parser.add_argument('--screen-games', type=int, default=20)
    parser.add_argument('--screen-sims', type=int, default=200)
    parser.add_argument('--refine-games', type=int, default=50)
    parser.add_argument('--refine-sims', type=int, default=600)
    parser.add_argument('--refine-positions', type=int, default=15)
    parser.add_argument('--parallel', type=int, default=16)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--screen-only', action='store_true')
    args = parser.parse_args()
    if min(args.screen_games, args.screen_sims, args.refine_games, args.refine_sims,
           args.parallel, args.threads) < 1 or not NUM_OPENING_MOVES <= args.refine_positions <= len(POSITIONS):
        parser.error(f'Positive budgets required and refine-positions must be between {NUM_OPENING_MOVES} and {len(POSITIONS)}')
    if max(args.screen_games, args.refine_games) >= 10_000:
        parser.error('Games per position must be below 10000 for distinct seed ranges')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    weight_hash = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    config = {'weights_sha256': weight_hash, 'size': SIZE, 'seed': SEED,
              'early_sample_moves': EARLY_SAMPLE_MOVES, 'symmetry': 'rotation180',
              'unique_positions': len(POSITIONS), 'screen_games': args.screen_games,
              'screen_sims': args.screen_sims, 'refine_games': args.refine_games,
              'refine_sims': args.refine_sims, 'refine_positions': args.refine_positions,
              'device': str(device), 'parallel': args.parallel, 'threads': args.threads}
    if PROGRESS.exists():
        progress = json.loads(PROGRESS.read_text(encoding='utf-8'))
        if progress['config'] != config:
            raise RuntimeError('Progress configuration differs. Archive the progress JSON before starting a different experiment.')
    else:
        progress = {'config': config, 'stages': {'1': {}, '2': {}}}
        save_json(PROGRESS, progress)
    ckpt = torch.load(args.weights, map_location='cpu', weights_only=True)
    nnet = HexNet(**ckpt['config'])
    nnet.load_state_dict(ckpt['net'])
    nnet.to(device).eval()
    print(f'Using {device}; fixed checkpoint {weight_hash[:12]}', flush=True)
    print(f'Evaluating {len(POSITIONS)} unique positions covering {len(ALL_POSITIONS)} squares', flush=True)
    print(f'Planned games: {len(POSITIONS) * args.screen_games + (0 if args.screen_only else args.refine_positions * args.refine_games)}', flush=True)

    with torch.inference_mode():
        run_stage(1, POSITIONS, args.screen_games, args.screen_sims, args.parallel, nnet, progress)
        screen = {m: summarise(progress['stages']['1'], m, args.screen_sims) for m in POSITIONS}
        # Closest to 50% are both the best provisional openings and the hardest swap decisions.
        shortlist = sorted(POSITIONS, key=lambda m: (abs(screen[m]['red_win_rate'] - 0.5), m))[:args.refine_positions]
        if not args.screen_only:
            run_stage(2, shortlist, args.refine_games, args.refine_sims, args.parallel, nnet, progress)

    evaluations = []
    for move in POSITIONS:
        refined = summarise(progress['stages']['2'], move, args.refine_sims)
        # Do not use incomplete refinement or pool different search budgets.
        if refined and refined['games'] != args.refine_games:
            refined = None
        chosen = refined or screen[move]
        evaluations.append({'move': list(move), 'screening': screen[move], 'refinement': refined,
                            'red_win_rate': chosen['red_win_rate'], 'blue_win_rate': chosen['blue_win_rate'],
                            'p1_worst_case_win_rate': chosen['p1_worst_case_win_rate'],
                            'should_swap': chosen['red_win_rate'] > 0.5,
                            'swap_uncertain': chosen['swap_uncertain'],
                            'source': 'refinement' if refined else 'screening'})
    refined_entries = [e for e in evaluations if e['source'] == 'refinement']
    candidates = refined_entries if len(refined_entries) >= NUM_OPENING_MOVES else evaluations
    ranked = sorted(candidates, key=lambda e: (-e['p1_worst_case_win_rate'], e['move']))
    # Rank unique opening classes before mirroring, so rotated duplicates
    # cannot consume two of the five opening slots.
    by_move = {tuple(e['move']): e for e in evaluations}
    expanded_evaluations = []
    for move in ALL_POSITIONS:
        representative = canonical_move(move)
        entry = dict(by_move[representative])
        entry['move'] = list(move)
        entry['evaluated_move'] = list(representative)
        entry['mirrored'] = move != representative
        expanded_evaluations.append(entry)

    book = {'opening_moves': [e['move'] for e in ranked[:NUM_OPENING_MOVES]],
            'swap_positions': [e['move'] for e in expanded_evaluations if e['should_swap']],
            'evaluations': expanded_evaluations, 'config': config,
            'unique_positions_evaluated': len(evaluations),
            'actual_games_played': sum(len(games) for stage in progress['stages'].values()
                                       for games in stage.values()),
            'refinement_complete': len(refined_entries) == args.refine_positions}
    save_json(OUTPUT, book)
    print('Best opening moves:', book['opening_moves'])
    print('Swap positions:', book['swap_positions'])
    print(f'Saved {OUTPUT}')


if __name__ == '__main__':
    main()

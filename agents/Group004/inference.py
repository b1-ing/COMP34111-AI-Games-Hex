
# might implement cache for already evaluated board states that mcts sends

import numpy as np
import torch
from src.Colour import Colour
import json
from pathlib import Path
from functools import lru_cache
from random import choice
OPENING_BOOK_PATH = Path(__file__).parent / "opening_book.json"


EMPTY, RED_ID, BLUE_ID = 0, 1, 2

def colour_id(c):
    if c is None:
        return 0
    if isinstance(c, Colour):
        return c.value + 1
    return int(c)


def board_array(board):
    if isinstance(board, np.ndarray):
        return board.astype(np.int8, copy=False)

    return np.array([
        [colour_id(cell) for cell in row]
        for row in board
    ], dtype=np.int8)


def encode(board, player):
    board = board_array(board)
    if isinstance(player, Colour):
        player = colour_id(player) # whos playing?

    single = board.ndim == 2
    if single:
        board = board[None]
    player = np.broadcast_to(np.asarray(player, dtype=np.int8), board.shape[:1])

    blue = player == BLUE_ID  # one True/False per board
    board = np.where(blue[:, None, None], np.swapaxes(board, 1, 2), board)  # all the blue boards transposed

    p = player[:, None, None]
    player_board = (board == p).astype(np.float32)

    opponent = 3 - p
    opponent_board = (board == opponent).astype(np.float32)
    edge_board = np.ones_like(player_board)

    x = np.stack([player_board, opponent_board, edge_board], axis=1)

    return x[0] if single else x


def get_legal_mask(game,board):

    if game.current_player == Colour.BLUE:
        board = board.T

    return (board == 0).flatten()


def predict_batch(games, nnet):
    """
For TALIN!!!

Called by MCTS to evaluate a batch of unexplored leaf game states
using the trained neural network.
"""
    if not games:
        return np.empty((0, nnet.n * nnet.n), dtype=np.float32), np.empty((0,), dtype=np.float32)
    boards = np.stack([board_array(game.board) for game in games])
    players = np.array([colour_id(game.current_player) for game in games], np.int8)

    return predict_arrays(boards, players, nnet)


def predict_arrays(boards, players, nnet):

    n = nnet.n
    boards = np.asarray(boards, np.int8)
    players = np.asarray(players, np.int8)

    if len(boards)==0:
        return (
            np.empty((0, n * n), dtype=np.float32),
            np.empty((0,), dtype=np.float32)
        )

    xp = encode(boards, players)
    masks = (xp[:, 0] + xp[:, 1] == 0).reshape(len(boards), -1)

    device = next(nnet.parameters()).device
    x = torch.from_numpy(xp).to(device)
    mask = torch.from_numpy(masks).to(device)

    with torch.inference_mode():
        with torch.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits, values = nnet(x)
        logits = logits.float().masked_fill(~mask, float("-inf"))
        values = values.float()
        policies = torch.softmax(logits, dim=1)

    policies = policies.cpu().numpy().reshape(-1, n, n)
    values = values.cpu().numpy().reshape(-1)

    blue = players == BLUE_ID  # replaces the games / Colour.BLUE loop
    policies[blue] = policies[blue].transpose(0, 2, 1)

    return policies.reshape(-1, n*n), values



@lru_cache(maxsize=1)
def load_opening_book():
    with open(OPENING_BOOK_PATH, "r") as f:
        book = json.load(f)

    opening_moves = [
        tuple(move) for move in book["opening_moves"]
    ]

    swap_positions = {
        tuple(move) for move in book["swap_positions"]
    }

    return opening_moves, swap_positions


def get_opening_move():
    opening_moves, _ = load_opening_book()

    return choice(opening_moves)


def should_swap_opening(game):
    _, swap_positions = load_opening_book()

    for r in range(game.SIZE):
        for c in range(game.SIZE):
            if game.board[r][c] == Colour.RED:
                return (r, c) in swap_positions

    return False
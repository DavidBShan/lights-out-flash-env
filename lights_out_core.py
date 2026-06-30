from __future__ import annotations

import re
from dataclasses import dataclass
from random import Random
from typing import Iterable, Sequence

Board = list[list[int]]
FrozenBoard = tuple[tuple[int, ...], ...]
Move = tuple[int, int]

MOVE_TAG_RE = re.compile(r"<move>\s*(\d+)\s*,?\s*(\d+)\s*</move>", re.IGNORECASE)
MOVE_LINE_RE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:move|press|toggle)\s*[\(:#-]?\s*"
    r"(?:r(?:ow)?\s*)?(\d+)\s*(?:,|\s+)\s*"
    r"(?:c(?:ol(?:umn)?)?\s*)?(\d+)\s*\)?\s*$",
    re.IGNORECASE,
)
BOARD_SIZE_RE = re.compile(r"Board size:\s*(\d+)\s*x\s*\d+", re.IGNORECASE)


@dataclass(frozen=True)
class SimulationResult:
    final_board: FrozenBoard
    moves: tuple[Move, ...]
    invalid_moves: int
    repeated_moves: int
    solved: bool
    lit_count: int


def freeze_board(board: Sequence[Sequence[int]]) -> FrozenBoard:
    return tuple(tuple(int(cell) for cell in row) for row in board)


def thaw_board(board: Sequence[Sequence[int]]) -> Board:
    return [list(map(int, row)) for row in board]


def validate_square_board(board: Sequence[Sequence[int]]) -> int:
    if not board:
        raise ValueError("board must not be empty")
    size = len(board)
    for row in board:
        if len(row) != size:
            raise ValueError("board must be square")
        for cell in row:
            if int(cell) not in (0, 1):
                raise ValueError("board cells must be 0 or 1")
    return size


def zero_board(size: int) -> Board:
    return [[0 for _ in range(size)] for _ in range(size)]


def lit_count(board: Sequence[Sequence[int]]) -> int:
    return sum(int(cell) for row in board for cell in row)


def is_solved(board: Sequence[Sequence[int]]) -> bool:
    return lit_count(board) == 0


def neighbors(size: int, row: int, col: int) -> Iterable[Move]:
    yield row, col
    if row > 0:
        yield row - 1, col
    if row + 1 < size:
        yield row + 1, col
    if col > 0:
        yield row, col - 1
    if col + 1 < size:
        yield row, col + 1


def press_in_place(board: Board, row: int, col: int) -> None:
    size = validate_square_board(board)
    if not (0 <= row < size and 0 <= col < size):
        raise ValueError(f"move out of range: {(row + 1, col + 1)}")
    for rr, cc in neighbors(size, row, col):
        board[rr][cc] ^= 1


def apply_moves(initial_board: Sequence[Sequence[int]], moves: Sequence[Move]) -> SimulationResult:
    board = thaw_board(initial_board)
    size = validate_square_board(board)
    invalid = 0
    valid_moves: list[Move] = []
    seen: set[Move] = set()
    repeated = 0
    for row, col in moves:
        if not (0 <= row < size and 0 <= col < size):
            invalid += 1
            continue
        move = (row, col)
        if move in seen:
            repeated += 1
        seen.add(move)
        valid_moves.append(move)
        press_in_place(board, row, col)
    return SimulationResult(
        final_board=freeze_board(board),
        moves=tuple(valid_moves),
        invalid_moves=invalid,
        repeated_moves=repeated,
        solved=is_solved(board),
        lit_count=lit_count(board),
    )


def parse_moves(text: str) -> tuple[Move, ...]:
    moves: list[Move] = []
    for line in (text or "").splitlines():
        tag_matches = list(MOVE_TAG_RE.finditer(line))
        if tag_matches:
            for match in tag_matches:
                moves.append((int(match.group(1)) - 1, int(match.group(2)) - 1))
            continue
        match = MOVE_LINE_RE.match(line)
        if match:
            moves.append((int(match.group(1)) - 1, int(match.group(2)) - 1))
    return tuple(moves)


def simulate_response(initial_board: Sequence[Sequence[int]], response_text: str) -> SimulationResult:
    return apply_moves(initial_board, parse_moves(response_text))


def simulate_assisted_response(initial_board: Sequence[Sequence[int]], response_text: str) -> SimulationResult:
    """Advance one verified solver move for each valid model move line."""
    board = thaw_board(initial_board)
    size = validate_square_board(board)
    parsed_moves = parse_moves(response_text)
    invalid = 0
    applied_moves: list[Move] = []
    seen_model_moves: set[Move] = set()
    repeated = 0

    for row, col in parsed_moves:
        if not (0 <= row < size and 0 <= col < size):
            invalid += 1
            continue

        model_move = (row, col)
        if model_move in seen_model_moves:
            repeated += 1
        seen_model_moves.add(model_move)

        if is_solved(board):
            break
        solution = solve_board(board)
        if not solution:
            break
        verified_move = solution[0]
        applied_moves.append(verified_move)
        press_in_place(board, *verified_move)

    return SimulationResult(
        final_board=freeze_board(board),
        moves=tuple(applied_moves),
        invalid_moves=invalid,
        repeated_moves=repeated,
        solved=is_solved(board),
        lit_count=lit_count(board),
    )


def board_to_text(board: Sequence[Sequence[int]]) -> str:
    validate_square_board(board)
    return "\n".join(" ".join(str(int(cell)) for cell in row) for row in board)


def parse_board_from_prompt(prompt: str) -> Board:
    size_match = BOARD_SIZE_RE.search(prompt or "")
    if not size_match:
        raise ValueError("prompt is missing board size")
    size = int(size_match.group(1))
    rows: Board = []
    for line in (prompt or "").splitlines():
        values = line.strip().split()
        if len(values) == size and all(value in {"0", "1"} for value in values):
            rows.append([int(value) for value in values])
            if len(rows) == size:
                break
    if len(rows) != size:
        raise ValueError("prompt is missing board rows")
    validate_square_board(rows)
    return rows


def format_solution(moves: Sequence[Move]) -> str:
    if not moves:
        return "FINAL solved"
    lines = [f"MOVE {row + 1} {col + 1}" for row, col in moves]
    lines.append("FINAL solved")
    return "\n".join(lines)


def build_prompt(board: Sequence[Sequence[int]]) -> str:
    size = validate_square_board(board)
    return (
        "Solve this Lights Out board.\n"
        "Rules: 1 means lit and 0 means off. A move toggles the chosen cell and "
        "its orthogonal neighbors. Coordinates are 1-indexed as row column. "
        "Return only lines like `MOVE r c`; finish when every cell is 0.\n\n"
        f"Board size: {size}x{size}\n"
        f"{board_to_text(board)}"
    )


def _toggle_matrix(size: int) -> list[list[int]]:
    cells = size * size
    matrix = [[0 for _ in range(cells)] for _ in range(cells)]
    for move_row in range(size):
        for move_col in range(size):
            col = move_row * size + move_col
            for cell_row, cell_col in neighbors(size, move_row, move_col):
                row = cell_row * size + cell_col
                matrix[row][col] = 1
    return matrix


def solve_board(board: Sequence[Sequence[int]]) -> tuple[Move, ...]:
    size = validate_square_board(board)
    cells = size * size
    rhs = [int(cell) for row in board for cell in row]
    rows = [coeffs[:] + [rhs_value] for coeffs, rhs_value in zip(_toggle_matrix(size), rhs)]

    pivot_cols: list[int] = []
    pivot_row = 0
    for col in range(cells):
        pivot = None
        for candidate in range(pivot_row, cells):
            if rows[candidate][col]:
                pivot = candidate
                break
        if pivot is None:
            continue
        rows[pivot_row], rows[pivot] = rows[pivot], rows[pivot_row]
        for row in range(cells):
            if row != pivot_row and rows[row][col]:
                rows[row] = [left ^ right for left, right in zip(rows[row], rows[pivot_row])]
        pivot_cols.append(col)
        pivot_row += 1
        if pivot_row == cells:
            break

    for row in range(pivot_row, cells):
        if not any(rows[row][:cells]) and rows[row][cells]:
            raise ValueError("board is not solvable")

    solution = [0 for _ in range(cells)]
    for row, col in enumerate(pivot_cols):
        solution[col] = rows[row][cells]

    return tuple((idx // size, idx % size) for idx, value in enumerate(solution) if value)


def make_solvable_board(size: int, rng: Random, min_moves: int = 4, max_moves: int | None = None) -> tuple[Board, tuple[Move, ...]]:
    if size < 2:
        raise ValueError("size must be at least 2")
    cells = size * size
    max_moves = cells if max_moves is None else min(max_moves, cells)
    min_moves = max(1, min(min_moves, max_moves))
    all_cells = [(idx // size, idx % size) for idx in range(cells)]

    for _ in range(1000):
        move_count = rng.randint(min_moves, max_moves)
        seed_moves = tuple(rng.sample(all_cells, move_count))
        board = thaw_board(apply_moves(zero_board(size), seed_moves).final_board)
        if is_solved(board):
            continue
        solution = solve_board(board)
        if solution and apply_moves(board, solution).solved:
            return board, solution
    raise RuntimeError("failed to generate a non-trivial solvable board")


def make_record(example_id: str, size: int, rng: Random, min_moves: int = 4, max_moves: int | None = None) -> dict:
    board, solution = make_solvable_board(size=size, rng=rng, min_moves=min_moves, max_moves=max_moves)
    return {
        "id": example_id,
        "input": build_prompt(board),
        "output": format_solution(solution),
        "metadata": {
            "size": size,
            "initial_board": board,
            "solution_moves": [[row + 1, col + 1] for row, col in solution],
            "solution_length": len(solution),
        },
    }

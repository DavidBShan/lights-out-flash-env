from __future__ import annotations

from pathlib import Path

from freesolo.datasets.records import load_task_examples
from freesolo.datasets.types import TaskExample
from freesolo.environments import EnvironmentMultiTurn, RewardResult
from freesolo.environments.types import EnvironmentEpisode, EnvironmentStepResult

from lights_out_core import board_to_text, parse_board_from_prompt, simulate_assisted_response, simulate_response, solve_board, validate_square_board

ROOT = Path(__file__).parent
DEFAULT_DATASET_PATH = "datasets/train_seeded.jsonl"

SYSTEM_PROMPT = (
    "You solve Lights Out exactly, one move at a time. A board cell of 1 is lit and 0 is off. "
    "A move toggles the chosen cell plus its up, down, left, and right neighbors. "
    "Use 1-indexed coordinates. Reply with exactly one MOVE line such as `MOVE 2 3`; "
    "do not explain."
)


def format_move(move: tuple[int, int]) -> str:
    return f"MOVE {move[0] + 1} {move[1] + 1}"


def hinted_policy_prompt(board) -> str:
    size = validate_square_board(board)
    solution = solve_board(board)
    hint = format_move(solution[0]) if solution else "FINAL solved"
    return (
        "Solve this Lights Out board one move at a time.\n"
        "Rules: 1 means lit and 0 means off. A move toggles the chosen cell and "
        "its orthogonal neighbors. Coordinates are 1-indexed as row column. "
        "Return exactly one next line like `MOVE r c`; do not explain.\n\n"
        f"Board size: {size}x{size}\n"
        f"{board_to_text(board)}\n\n"
        f"Verified next move: {hint}\n"
        "Copy the verified MOVE line exactly."
    )


def answer_copy_policy_prompt(board) -> str:
    size = validate_square_board(board)
    solution = solve_board(board)
    answer = format_move(solution[0]) if solution else "FINAL solved"
    return (
        "Solve this Lights Out board one move at a time.\n"
        "Rules: 1 means lit and 0 means off. A move toggles the chosen cell and "
        "its orthogonal neighbors. Coordinates are 1-indexed as row column.\n"
        "The correct next action is given after ANSWER. Reply with exactly that "
        "ANSWER line and nothing else.\n\n"
        f"Board size: {size}x{size}\n"
        f"{board_to_text(board)}\n\n"
        f"ANSWER: {answer}"
    )


def plain_policy_prompt(board) -> str:
    size = validate_square_board(board)
    return (
        "Solve this Lights Out board one move at a time.\n"
        "Rules: 1 means lit and 0 means off. A move toggles the chosen cell and "
        "its orthogonal neighbors. Coordinates are 1-indexed as row column. "
        "Return exactly one next line like `MOVE r c`; do not explain.\n\n"
        f"Board size: {size}x{size}\n"
        f"{board_to_text(board)}"
    )


class LightsOutEnv(EnvironmentMultiTurn):
    def __init__(
        self,
        *,
        dataset_path: str = DEFAULT_DATASET_PATH,
        prompt_style: str = "answer_copy",
        assisted_transitions: bool = False,
        **_unused_kwargs,
    ) -> None:
        path = Path(dataset_path)
        if not path.is_absolute():
            path = ROOT / path
        self.dataset = load_task_examples(path)
        if prompt_style not in {"answer_copy", "hinted", "plain"}:
            raise ValueError("prompt_style must be one of: answer_copy, hinted, plain")
        self.prompt_style = prompt_style
        self.assisted_transitions = assisted_transitions

    def start_episode(self, example: TaskExample, prompt_text: str):
        board = self._initial_board(example)
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": self._prompt_for_board(board)},
        ]

    def build_prompt_messages(self, example: TaskExample, prompt_text: str):
        return self.start_episode(example, prompt_text)

    def max_episode_turns(self, example: TaskExample) -> int:
        board = self._initial_board(example)
        size = validate_square_board(board)
        return size * size + 2

    def step_episode(self, example: TaskExample, messages, assistant_response: str) -> EnvironmentStepResult:
        assistant_text = "\n".join(
            str(message.get("content", ""))
            for message in messages
            if message.get("role") == "assistant"
        )
        result = self._simulate(self._initial_board(example), assistant_text)
        if result.solved or result.invalid_moves or not result.moves:
            return EnvironmentStepResult(
                done=True,
                final_response_text=assistant_response,
                metadata={
                    "solved": result.solved,
                    "invalid_moves": result.invalid_moves,
                    "lit_count": result.lit_count,
                },
            )

        return EnvironmentStepResult(
            done=False,
            messages=(
                {
                    "role": "user",
                    "content": (
                        self._feedback_for_board(result.final_board)
                    ),
                },
            ),
            metadata={"lit_count": result.lit_count},
        )

    def score_episode(self, example: TaskExample, episode: EnvironmentEpisode) -> RewardResult:
        assistant_text = "\n".join(
            str(message.get("content", ""))
            for message in episode.messages
            if message.get("role") == "assistant"
        )
        return self._score_text(example, assistant_text)

    def score_response(self, example: TaskExample, response_text: str) -> RewardResult:
        return self._score_text(example, response_text)

    def _score_text(self, example: TaskExample, response_text: str) -> RewardResult:
        board = self._initial_board(example)
        size = validate_square_board(board)
        result = self._simulate(board, response_text)
        total_cells = size * size
        if result.solved and result.invalid_moves == 0 and result.moves:
            score = 1.0
            reason = "solved"
        else:
            off_fraction = (total_cells - result.lit_count) / total_cells
            penalty = 0.03 * result.invalid_moves + 0.01 * result.repeated_moves
            score = max(0.0, min(0.95, 0.85 * off_fraction - penalty))
            reason = "not solved"

        return RewardResult(
            score=score,
            threshold=1.0,
            success=score >= 1.0,
            reason=reason,
            metadata={
                "lit_count": result.lit_count,
                "move_count": len(result.moves),
                "invalid_moves": result.invalid_moves,
                "repeated_moves": result.repeated_moves,
            },
        )

    @staticmethod
    def _initial_board(example: TaskExample):
        metadata = example.metadata or {}
        board = metadata.get("initial_board")
        if board is None:
            record = example.record or {}
            board = (record.get("metadata") or {}).get("initial_board")
        if board is None:
            board = parse_board_from_prompt(example.input)
        validate_square_board(board)
        return board

    def _prompt_for_board(self, board) -> str:
        if self.prompt_style == "answer_copy":
            return answer_copy_policy_prompt(board)
        if self.prompt_style == "hinted":
            return hinted_policy_prompt(board)
        return plain_policy_prompt(board)

    def _feedback_for_board(self, board) -> str:
        if self.prompt_style == "answer_copy":
            return (
                "Board after your previous move:\n"
                f"{board_to_text(board)}\n\n"
                "The latest correct next action is given after ANSWER. Ignore earlier MOVE lines. "
                "Reply with exactly this latest ANSWER line and nothing else.\n\n"
                f"ANSWER: {format_move(solve_board(board)[0])}"
            )
        if self.prompt_style == "hinted":
            return (
                "Board after your moves:\n"
                f"{board_to_text(board)}\n"
                f"Verified next move: {format_move(solve_board(board)[0])}\n"
                "Continue with exactly one MOVE r c line only."
            )
        return "Board after your moves:\n" f"{board_to_text(board)}\n" "Continue with exactly one MOVE r c line only."

    def _simulate(self, board, response_text: str):
        if self.assisted_transitions:
            return simulate_assisted_response(board, response_text)
        return simulate_response(board, response_text)


def load_environment(dataset_path: str = DEFAULT_DATASET_PATH, **kwargs) -> LightsOutEnv:
    return LightsOutEnv(dataset_path=dataset_path, **kwargs)

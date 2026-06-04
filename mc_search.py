from __future__ import annotations

import math
import random
from dataclasses import dataclass

from seq_ops import generate_initial_sequence, mutate_sequence
from simple_score import simple_score, SimpleScoreResult


@dataclass
class MCSearchResult:
    """
    Monte Carlo 搜索结果。

    这里同时保存初始状态、历史最好状态和最终状态。
    """

    target_structure: str

    initial_sequence: str
    initial_score: float
    initial_result: SimpleScoreResult

    best_sequence: str
    best_score: float
    best_step: int
    best_result: SimpleScoreResult

    final_sequence: str
    final_score: float
    final_result: SimpleScoreResult

    accepted_moves: int
    total_steps: int
    history: list[dict]


def accept_move(
    old_score: float,
    new_score: float,
    temperature: float,
    rng: random.Random,
) -> bool:
    """
    根据 Metropolis 规则判断是否接受新序列。

    约定：
        score 越小越好。

    规则：
        1. 如果新分数更低，接受。
        2. 如果新分数相等，接受。
        3. 如果新分数更高，以 exp(-delta / temperature) 的概率接受。

    注意：
        这里的 temperature 是搜索温度，不是物理温度。
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive.")

    delta = new_score - old_score

    if delta <= 0:
        return True

    accept_probability = math.exp(-delta / temperature)

    return rng.random() < accept_probability


def evaluate_sequence(
    sequence: str,
    target_structure: str,
    gc_min: float,
    gc_max: float,
    max_invalid_pairs: int,
    min_loop_length: int,
    lambda_target_pair: float,
    lambda_target_type: float,
    lambda_competing_pair: float,
    lambda_competing_stack: float,
    lambda_gc_outside: float,
    lambda_gc_center: float,
) -> SimpleScoreResult:
    """
    对序列进行统一评分。

    这个函数只是 simple_score() 的一层包装，
    目的是避免在 MC 循环里重复写一长串参数。
    """
    return simple_score(
        sequence=sequence,
        target_structure=target_structure,
        gc_min=gc_min,
        gc_max=gc_max,
        max_invalid_pairs=max_invalid_pairs,
        min_loop_length=min_loop_length,
        lambda_target_pair=lambda_target_pair,
        lambda_target_type=lambda_target_type,
        lambda_competing_pair=lambda_competing_pair,
        lambda_competing_stack=lambda_competing_stack,
        lambda_gc_outside=lambda_gc_outside,
        lambda_gc_center=lambda_gc_center,
    )


def run_mc_search(
    target_structure: str,
    n_steps: int = 1000,
    temperature: float = 0.1,
    gc_min: float = 0.35,
    gc_max: float = 0.65,
    max_invalid_pairs: int = 0,
    min_loop_length: int = 3,
    p_pair_mutation: float = 0.5,
    p_asymmetric_pair_mutation: float = 0.0,
    lambda_target_pair: float = 1.0,
    lambda_target_type: float = 0.5,
    lambda_competing_pair: float = 1.0,
    lambda_competing_stack: float = 2.0,
    lambda_gc_outside: float = 1.0,
    lambda_gc_center: float = 0.1,
    initial_sequence: str | None = None,
    rng_seed: int | None = None,
    save_history: bool = True,
) -> MCSearchResult:
    """
    运行最小版 Monte Carlo 搜索。

    输入：
        target_structure:
            目标 dot-bracket 二级结构。

        n_steps:
            Monte Carlo 总步数。

        temperature:
            搜索温度。
            温度越低，越贪心；
            温度越高，越容易接受更差的序列。

        gc_min, gc_max:
            GC 含量允许范围。

        max_invalid_pairs:
            simple_check 中允许的最大非法配对数。

        min_loop_length:
            判断潜在非目标配对时使用的最小 loop 长度。

        p_pair_mutation:
            发生 stem 对称配对突变的概率。

        p_asymmetric_pair_mutation:
            发生 stem 单侧非对称突变的概率。
            默认是 0，保持和旧版搜索完全兼容。

        lambda_target_pair:
            目标配对非法比例的权重。

        lambda_target_type:
            目标配对类型惩罚的权重。

        lambda_competing_pair:
            非目标潜在配对惩罚的权重。

        lambda_competing_stack:
            非目标竞争 stack 惩罚的权重。

        lambda_gc_outside:
            GC 超界惩罚的权重。

        lambda_gc_center:
            GC 偏离中心惩罚的权重。

        initial_sequence:
            如果提供，就从该序列开始；
            如果不提供，就自动生成一个初始序列。

        rng_seed:
            随机种子。
            设置后可以保证结果可复现。

        save_history:
            是否保存每一步的搜索记录。

    输出：
        MCSearchResult
    """
    if n_steps <= 0:
        raise ValueError("n_steps must be positive.")

    if not 0.0 <= p_pair_mutation <= 1.0:
        raise ValueError("p_pair_mutation must be between 0 and 1.")

    if not 0.0 <= p_asymmetric_pair_mutation <= 1.0:
        raise ValueError("p_asymmetric_pair_mutation must be between 0 and 1.")

    rng = random.Random(rng_seed)

    if initial_sequence is None:
        current_sequence = generate_initial_sequence(
            target_structure=target_structure,
            gc_min=gc_min,
            gc_max=gc_max,
            rng=rng,
        )
    else:
        current_sequence = initial_sequence.upper()

    current_result = evaluate_sequence(
        sequence=current_sequence,
        target_structure=target_structure,
        gc_min=gc_min,
        gc_max=gc_max,
        max_invalid_pairs=max_invalid_pairs,
        min_loop_length=min_loop_length,
        lambda_target_pair=lambda_target_pair,
        lambda_target_type=lambda_target_type,
        lambda_competing_pair=lambda_competing_pair,
        lambda_competing_stack=lambda_competing_stack,
        lambda_gc_outside=lambda_gc_outside,
        lambda_gc_center=lambda_gc_center,
    )

    initial_sequence = current_sequence
    initial_score = current_result.score
    initial_result = current_result

    best_sequence = current_sequence
    best_score = current_result.score
    best_step = 0
    best_result = current_result

    accepted_moves = 0
    history = []

    if save_history:
        history.append(
            {
                "step": 0,
                "current_score": current_result.score,
                "proposed_score": current_result.score,
                "best_score": best_score,
                "accepted": True,
                "delta": 0.0,
                "current_sequence": current_sequence,
                "proposed_sequence": current_sequence,
                "best_sequence": best_sequence,
            }
        )

    for step in range(1, n_steps + 1):
        proposed_sequence = mutate_sequence(
            sequence=current_sequence,
            target_structure=target_structure,
            p_pair_mutation=p_pair_mutation,
            p_asymmetric_pair_mutation=p_asymmetric_pair_mutation,
            rng=rng,
        )

        proposed_result = evaluate_sequence(
            sequence=proposed_sequence,
            target_structure=target_structure,
            gc_min=gc_min,
            gc_max=gc_max,
            max_invalid_pairs=max_invalid_pairs,
            min_loop_length=min_loop_length,
            lambda_target_pair=lambda_target_pair,
            lambda_target_type=lambda_target_type,
            lambda_competing_pair=lambda_competing_pair,
            lambda_competing_stack=lambda_competing_stack,
            lambda_gc_outside=lambda_gc_outside,
            lambda_gc_center=lambda_gc_center,
        )

        delta = proposed_result.score - current_result.score

        accepted = accept_move(
            old_score=current_result.score,
            new_score=proposed_result.score,
            temperature=temperature,
            rng=rng,
        )

        if accepted:
            current_sequence = proposed_sequence
            current_result = proposed_result
            accepted_moves += 1

            if current_result.score < best_score:
                best_sequence = current_sequence
                best_score = current_result.score
                best_step = step
                best_result = current_result

        if save_history:
            history.append(
                {
                    "step": step,
                    "current_score": current_result.score,
                    "proposed_score": proposed_result.score,
                    "best_score": best_score,
                    "accepted": accepted,
                    "delta": delta,
                    "current_sequence": current_sequence,
                    "proposed_sequence": proposed_sequence,
                    "best_sequence": best_sequence,
                }
            )

    final_sequence = current_sequence
    final_score = current_result.score
    final_result = current_result

    return MCSearchResult(
        target_structure=target_structure,
        initial_sequence=initial_sequence,
        initial_score=initial_score,
        initial_result=initial_result,
        best_sequence=best_sequence,
        best_score=best_score,
        best_step=best_step,
        best_result=best_result,
        final_sequence=final_sequence,
        final_score=final_score,
        final_result=final_result,
        accepted_moves=accepted_moves,
        total_steps=n_steps,
        history=history,
    )


def print_score_components(result: SimpleScoreResult) -> None:
    """
    打印 simple_score 的分项结果。

    注意：
        运行输出统一使用英文。
    """
    for key, value in result.components.items():
        print(f"  {key}: {value:.6f}")


def print_mc_summary(result: MCSearchResult) -> None:
    """
    打印 Monte Carlo 搜索结果摘要。

    注意：
        运行输出统一使用英文。
    """
    acceptance_rate = result.accepted_moves / result.total_steps

    print("=" * 50)
    print("Monte Carlo search summary")
    print("=" * 50)
    print("Target structure:", result.target_structure)
    print()

    print("Initial sequence:", result.initial_sequence)
    print("Initial score:", f"{result.initial_score:.6f}")
    print("Initial score components:")
    print_score_components(result.initial_result)
    print()

    print("Best sequence:", result.best_sequence)
    print("Best score:", f"{result.best_score:.6f}")
    print("Best step:", result.best_step)
    print("Best score components:")
    print_score_components(result.best_result)
    print()

    print("Final sequence:", result.final_sequence)
    print("Final score:", f"{result.final_score:.6f}")
    print("Final score components:")
    print_score_components(result.final_result)
    print()

    print("Accepted moves:", result.accepted_moves, "/", result.total_steps)
    print("Acceptance rate:", f"{acceptance_rate:.4f}")

    if acceptance_rate > 0.9:
        print("Warning: acceptance rate is very high. The temperature may be too high or the score landscape may be too flat.")

    elif acceptance_rate < 0.1:
        print("Warning: acceptance rate is very low. The temperature may be too low or the score landscape may be too sharp.")


if __name__ == "__main__":
    target_structure = "((((..((...))..(((....)))..))))...(((((..((...))..)))))"

    result = run_mc_search(
        target_structure=target_structure,
        n_steps=1000,
        temperature=0.01,
        gc_min=0.30,
        gc_max=0.75,
        max_invalid_pairs=0,
        min_loop_length=3,
        p_pair_mutation=0.5,
        p_asymmetric_pair_mutation=0.0,
        lambda_target_pair=1.0,
        lambda_target_type=0.5,
        lambda_competing_pair=1.0,
        lambda_competing_stack=2.0,
        lambda_gc_outside=1.0,
        lambda_gc_center=0.1,
        rng_seed=42,
        save_history=True,
    )

    print_mc_summary(result)
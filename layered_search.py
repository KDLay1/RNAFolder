from __future__ import annotations

from dataclasses import dataclass

from mc_search import MCSearchResult, print_score_components, run_mc_search
from simple_score import SimpleScoreResult, simple_score


DEFAULT_SCORE_KWARGS = {
    "gc_min": 0.30,
    "gc_max": 0.75,
    "max_invalid_pairs": 0,
    "min_loop_length": 3,
    "lambda_target_pair": 1.0,
    "lambda_target_type": 0.5,
    "lambda_competing_pair": 1.0,
    "lambda_competing_stack": 2.0,
    "lambda_gc_outside": 1.0,
    "lambda_gc_center": 0.1,
}


@dataclass
class SeedCandidate:
    """
    seed pool 里保存的一条候选序列。

    score 越低越好。
    source 用来记录它来自第一层、第二层，还是某次搜索的 best/final。
    """

    sequence: str
    score: float
    result: SimpleScoreResult
    source: str


@dataclass
class LayeredSearchResult:
    """
    两层搜索结果。

    stage1_pool:
        第一层多次短 MC 得到的种子池。

    stage2_pool:
        从 stage1_pool 出发进一步深挖后的种子池。

    stage1_runs / stage2_runs:
        保存每次 MC 的摘要结果，方便后续调试接受率、初末分数等。
    """

    target_structure: str
    stage1_pool: list[SeedCandidate]
    stage2_pool: list[SeedCandidate]
    best_candidate: SeedCandidate
    stage1_runs: list[MCSearchResult]
    stage2_runs: list[MCSearchResult]


def hamming_distance(sequence_a: str, sequence_b: str) -> int:
    """
    计算两条等长序列的 Hamming 距离。
    """
    if len(sequence_a) != len(sequence_b):
        raise ValueError("Sequences must have the same length.")

    return sum(base_a != base_b for base_a, base_b in zip(sequence_a, sequence_b))


def evaluate_candidate(
    sequence: str,
    target_structure: str,
    score_kwargs: dict,
) -> SimpleScoreResult:
    """
    使用 simple_score 对候选序列统一评分。
    """
    return simple_score(
        sequence=sequence,
        target_structure=target_structure,
        **score_kwargs,
    )


class SeedPool:
    """
    保存当前最好的若干条候选序列。

    它做三件事：
        1. 按 score 从低到高排序；
        2. 自动去掉完全重复的序列；
        3. 可选地用 min_hamming_distance 保留一定多样性。

    注意：
        多样性约束不是硬科学结论，只是为了防止 pool 里塞满几乎一样的链。
    """

    def __init__(
        self,
        max_size: int = 12,
        min_hamming_distance: int = 0,
    ) -> None:
        if max_size <= 0:
            raise ValueError("max_size must be positive.")

        if min_hamming_distance < 0:
            raise ValueError("min_hamming_distance must not be negative.")

        self.max_size = max_size
        self.min_hamming_distance = min_hamming_distance
        self._candidates: list[SeedCandidate] = []

    @property
    def candidates(self) -> list[SeedCandidate]:
        return list(self._candidates)

    def add(self, candidate: SeedCandidate) -> bool:
        """
        尝试向 seed pool 中加入一条候选序列。

        返回：
            True  表示 pool 被改变；
            False 表示该候选被丢弃。
        """
        candidate.sequence = candidate.sequence.upper()

        # 先处理完全重复：同一条序列只保留更低分版本。
        for index, old_candidate in enumerate(self._candidates):
            if candidate.sequence == old_candidate.sequence:
                if candidate.score < old_candidate.score:
                    self._candidates[index] = candidate
                    self._sort_and_trim()
                    return True

                return False

        # 再处理过近序列：如果太近，就只保留局部更好的那一条。
        if self.min_hamming_distance > 0:
            close_indices = [
                index for index, old_candidate in enumerate(self._candidates)
                if hamming_distance(candidate.sequence, old_candidate.sequence)
                < self.min_hamming_distance
            ]

            if close_indices:
                best_close_score = min(
                    self._candidates[index].score
                    for index in close_indices
                )

                if candidate.score >= best_close_score:
                    return False

                self._candidates = [
                    old_candidate
                    for index, old_candidate in enumerate(self._candidates)
                    if index not in close_indices
                ]

        self._candidates.append(candidate)
        self._sort_and_trim()
        return True

    def add_sequence(
        self,
        sequence: str,
        target_structure: str,
        score_kwargs: dict,
        source: str,
    ) -> bool:
        """
        对序列评分，然后加入 seed pool。
        """
        score_result = evaluate_candidate(
            sequence=sequence,
            target_structure=target_structure,
            score_kwargs=score_kwargs,
        )

        candidate = SeedCandidate(
            sequence=score_result.sequence,
            score=score_result.score,
            result=score_result,
            source=source,
        )

        return self.add(candidate)

    def best(self) -> SeedCandidate:
        if not self._candidates:
            raise RuntimeError("SeedPool is empty.")

        return self._candidates[0]

    def _sort_and_trim(self) -> None:
        self._candidates.sort(key=lambda candidate: candidate.score)
        del self._candidates[self.max_size:]


def merge_score_kwargs(overrides: dict | None) -> dict:
    """
    合并默认评分参数和用户传入参数。
    """
    score_kwargs = dict(DEFAULT_SCORE_KWARGS)

    if overrides:
        score_kwargs.update(overrides)

    return score_kwargs


def run_stage1_seed_search(
    target_structure: str,
    n_runs: int = 16,
    n_steps: int = 1200,
    temperature: float = 0.02,
    p_pair_mutation: float = 0.55,
    p_asymmetric_pair_mutation: float = 0.0,
    pool_size: int = 12,
    min_hamming_distance: int = 2,
    base_seed: int | None = 42,
    score_kwargs: dict | None = None,
) -> tuple[SeedPool, list[MCSearchResult]]:
    """
    第一层：多次独立短 MC，收集一批还不错的种子。

    这里默认不使用非对称突变，目的不是深挖，
    而是快速获得一组合法且分数较低的起点。
    """
    if n_runs <= 0:
        raise ValueError("n_runs must be positive.")

    score_kwargs = merge_score_kwargs(score_kwargs)
    pool = SeedPool(
        max_size=pool_size,
        min_hamming_distance=min_hamming_distance,
    )
    runs = []

    for run_index in range(n_runs):
        rng_seed = None if base_seed is None else base_seed + run_index

        result = run_mc_search(
            target_structure=target_structure,
            n_steps=n_steps,
            temperature=temperature,
            p_pair_mutation=p_pair_mutation,
            p_asymmetric_pair_mutation=p_asymmetric_pair_mutation,
            initial_sequence=None,
            rng_seed=rng_seed,
            save_history=False,
            **score_kwargs,
        )

        runs.append(result)

        pool.add_sequence(
            sequence=result.best_sequence,
            target_structure=target_structure,
            score_kwargs=score_kwargs,
            source=f"stage1/run{run_index}/best_step{result.best_step}",
        )

        pool.add_sequence(
            sequence=result.final_sequence,
            target_structure=target_structure,
            score_kwargs=score_kwargs,
            source=f"stage1/run{run_index}/final",
        )

    return pool, runs


def run_stage2_refinement(
    target_structure: str,
    seed_candidates: list[SeedCandidate],
    n_steps: int = 2500,
    temperature: float = 0.01,
    p_pair_mutation: float = 0.35,
    p_asymmetric_pair_mutation: float = 0.25,
    restarts_per_seed: int = 1,
    pool_size: int = 12,
    min_hamming_distance: int = 1,
    base_seed: int | None = 1042,
    score_kwargs: dict | None = None,
) -> tuple[SeedPool, list[MCSearchResult]]:
    """
    第二层：从第一层 seed pool 出发继续搜索。

    和第一层不同，这里默认允许一定比例的 stem 单侧突变。
    这会让搜索短暂经过非法配对中间态，
    但 simple_score 会用 target_pair_penalty 把它拉回合法目标结构附近。
    """
    if not seed_candidates:
        raise ValueError("seed_candidates cannot be empty.")

    if restarts_per_seed <= 0:
        raise ValueError("restarts_per_seed must be positive.")

    score_kwargs = merge_score_kwargs(score_kwargs)
    pool = SeedPool(
        max_size=pool_size,
        min_hamming_distance=min_hamming_distance,
    )
    runs = []

    for seed_index, seed_candidate in enumerate(seed_candidates):
        pool.add(seed_candidate)

        for restart_index in range(restarts_per_seed):
            if base_seed is None:
                rng_seed = None
            else:
                rng_seed = base_seed + seed_index * 100 + restart_index

            result = run_mc_search(
                target_structure=target_structure,
                n_steps=n_steps,
                temperature=temperature,
                p_pair_mutation=p_pair_mutation,
                p_asymmetric_pair_mutation=p_asymmetric_pair_mutation,
                initial_sequence=seed_candidate.sequence,
                rng_seed=rng_seed,
                save_history=False,
                **score_kwargs,
            )

            runs.append(result)

            pool.add_sequence(
                sequence=result.best_sequence,
                target_structure=target_structure,
                score_kwargs=score_kwargs,
                source=(
                    f"stage2/seed{seed_index}/restart{restart_index}"
                    f"/best_step{result.best_step}"
                ),
            )

            pool.add_sequence(
                sequence=result.final_sequence,
                target_structure=target_structure,
                score_kwargs=score_kwargs,
                source=f"stage2/seed{seed_index}/restart{restart_index}/final",
            )

    return pool, runs


def run_layered_search(
    target_structure: str,
    stage1_runs: int = 16,
    stage1_steps: int = 1200,
    stage1_temperature: float = 0.02,
    stage1_p_pair_mutation: float = 0.55,
    stage1_p_asymmetric_pair_mutation: float = 0.0,
    stage2_steps: int = 2500,
    stage2_temperature: float = 0.01,
    stage2_p_pair_mutation: float = 0.35,
    stage2_p_asymmetric_pair_mutation: float = 0.25,
    stage2_restarts_per_seed: int = 1,
    pool_size: int = 12,
    stage1_min_hamming_distance: int = 2,
    stage2_min_hamming_distance: int = 1,
    base_seed: int | None = 42,
    score_kwargs: dict | None = None,
) -> LayeredSearchResult:
    """
    执行两层搜索。

    结构是：
        多次短 MC -> seed pool -> 从 seed pool 逐条继续 MC refine。

    这样第二层不是孤立重新开始，
    而是在第一层已经找到的候选链附近继续局部深挖。
    """
    score_kwargs = merge_score_kwargs(score_kwargs)

    stage1_pool, first_runs = run_stage1_seed_search(
        target_structure=target_structure,
        n_runs=stage1_runs,
        n_steps=stage1_steps,
        temperature=stage1_temperature,
        p_pair_mutation=stage1_p_pair_mutation,
        p_asymmetric_pair_mutation=stage1_p_asymmetric_pair_mutation,
        pool_size=pool_size,
        min_hamming_distance=stage1_min_hamming_distance,
        base_seed=base_seed,
        score_kwargs=score_kwargs,
    )

    stage2_seed = stage1_pool.candidates

    stage2_pool, second_runs = run_stage2_refinement(
        target_structure=target_structure,
        seed_candidates=stage2_seed,
        n_steps=stage2_steps,
        temperature=stage2_temperature,
        p_pair_mutation=stage2_p_pair_mutation,
        p_asymmetric_pair_mutation=stage2_p_asymmetric_pair_mutation,
        restarts_per_seed=stage2_restarts_per_seed,
        pool_size=pool_size,
        min_hamming_distance=stage2_min_hamming_distance,
        base_seed=None if base_seed is None else base_seed + 10000,
        score_kwargs=score_kwargs,
    )

    return LayeredSearchResult(
        target_structure=target_structure,
        stage1_pool=stage1_pool.candidates,
        stage2_pool=stage2_pool.candidates,
        best_candidate=stage2_pool.best(),
        stage1_runs=first_runs,
        stage2_runs=second_runs,
    )


def print_candidate_table(
    candidates: list[SeedCandidate],
    title: str,
    max_items: int = 8,
) -> None:
    """
    打印候选序列摘要。
    """
    print(title)
    print("-" * len(title))

    for index, candidate in enumerate(candidates[:max_items], start=1):
        gc_content = candidate.result.check_result.gc_content
        competing_count = candidate.result.components["competing_pair_count"]

        print(
            f"#{index:02d} "
            f"score={candidate.score:.6f} "
            f"gc={gc_content:.3f} "
            f"competing_pairs={competing_count:.0f} "
            f"source={candidate.source}"
        )
        print(f"    {candidate.sequence}")

    print()


def print_layered_summary(result: LayeredSearchResult) -> None:
    """
    打印两层搜索摘要。
    """
    print("=" * 60)
    print("Layered RNA search summary")
    print("=" * 60)
    print("Target structure:", result.target_structure)
    print()

    print_candidate_table(result.stage1_pool, "Stage 1 seed pool")
    print_candidate_table(result.stage2_pool, "Stage 2 refined pool")

    best = result.best_candidate

    print("Best candidate")
    print("-" * 14)
    print("Sequence:", best.sequence)
    print("Score:", f"{best.score:.6f}")
    print("Source:", best.source)
    print("Score components:")
    print_score_components(best.result)
    print()

    if result.stage1_runs:
        stage1_acceptance = sum(
            run.accepted_moves / run.total_steps
            for run in result.stage1_runs
        ) / len(result.stage1_runs)
        print("Mean stage 1 acceptance rate:", f"{stage1_acceptance:.4f}")

    if result.stage2_runs:
        stage2_acceptance = sum(
            run.accepted_moves / run.total_steps
            for run in result.stage2_runs
        ) / len(result.stage2_runs)
        print("Mean stage 2 acceptance rate:", f"{stage2_acceptance:.4f}")


if __name__ == "__main__":
    target_structure = "((((..((...))..(((....)))..))))...(((((..((...))..)))))"

    result = run_layered_search(
        target_structure=target_structure,
        stage1_runs=4,
        stage1_steps=300,
        stage1_temperature=0.02,
        stage1_p_pair_mutation=0.55,
        stage1_p_asymmetric_pair_mutation=0.0,
        stage2_steps=500,
        stage2_temperature=0.01,
        stage2_p_pair_mutation=0.35,
        stage2_p_asymmetric_pair_mutation=0.25,
        stage2_restarts_per_seed=1,
        pool_size=5,
        stage1_min_hamming_distance=2,
        stage2_min_hamming_distance=1,
        base_seed=42,
    )

    print_layered_summary(result)

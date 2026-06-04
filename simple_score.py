from dataclasses import dataclass
from functools import lru_cache

from simple_ck import (
    SimpleCheckResult,
    calculate_gc_content,
    is_valid_pair,
    parse_dot_bracket,
    simple_check,
)


VALID_PAIRS = {
    ("G", "C"),
    ("C", "G"),
    ("A", "U"),
    ("U", "A"),
    ("G", "U"),
    ("U", "G"),
}


PAIR_TYPE_PENALTY = {
    ("G", "C"): 0.0,
    ("C", "G"): 0.0,
    ("A", "U"): 0.25,
    ("U", "A"): 0.25,
    ("G", "U"): 0.50,
    ("U", "G"): 0.50,
}


PAIR_COMPETITION_STRENGTH = {
    ("G", "C"): 1.00,
    ("C", "G"): 1.00,
    ("A", "U"): 0.70,
    ("U", "A"): 0.70,
    ("G", "U"): 0.40,
    ("U", "G"): 0.40,
}


@dataclass
class CompetingPair:
    """
    一个非目标潜在配对。

    它不一定真的会形成，只表示这个位置在序列上具备形成竞争结构的可能性。
    """

    i: int
    j: int
    base_i: str
    base_j: str
    strength: float


@dataclass
class SimpleScoreResult:
    """
    简单代理评分结果。

    注意：
        score 不是真实 RNA 自由能。
        它是一个低成本结构竞争代理分数，用于在大量突变搜索阶段快速比较候选序列。

    约定：
        score 越小越好。
    """

    sequence: str
    score: float
    passed: bool
    components: dict[str, float]
    check_result: SimpleCheckResult
    messages: list[str]


def normalize_pair(i: int, j: int) -> tuple[int, int]:
    """
    将配对位置统一写成 i < j 的形式。

    这样方便比较某个配对是不是目标结构中的配对。
    """
    if i < j:
        return i, j

    return j, i


@lru_cache(maxsize=256)
def cached_target_pairs(target_structure: str) -> tuple[tuple[int, int], ...]:
    """
    缓存目标结构解析结果。

    target_structure 在一次搜索里通常不变，
    因此没有必要在每一次打分时都重新解析 dot-bracket。
    """
    return tuple(parse_dot_bracket(target_structure))


def build_target_pair_set(target_structure: str) -> set[tuple[int, int]]:
    """
    将目标结构中的配对转成集合。

    例如：
        [(2, 6), (1, 7), (0, 8)]

    会变成：
        {(2, 6), (1, 7), (0, 8)}

    这里统一保证每一对都是 i < j。
    """
    target_pairs = cached_target_pairs(target_structure)

    return {normalize_pair(i, j) for i, j in target_pairs}


def target_pair_penalty(invalid_pair_count: int, total_pairs: int) -> float:
    """
    计算目标配对非法比例。

    如果目标结构中没有配对，则该项为 0。
    """
    if total_pairs == 0:
        return 0.0

    return invalid_pair_count / total_pairs


def target_pair_type_penalty(
    sequence: str,
    target_structure: str,
) -> float:
    """
    计算目标 stem 的配对类型惩罚。

    GC / CG 惩罚最低；
    AU / UA 惩罚中等；
    GU / UG 惩罚更高；
    非法配对惩罚最高。

    这个量不是真实能量，只是用于区分目标 stem 的粗略质量。
    """
    target_pairs = cached_target_pairs(target_structure)

    if len(target_pairs) == 0:
        return 0.0

    total_penalty = 0.0

    for i, j in target_pairs:
        pair = (sequence[i], sequence[j])

        if pair in PAIR_TYPE_PENALTY:
            total_penalty += PAIR_TYPE_PENALTY[pair]
        else:
            total_penalty += 1.0

    return total_penalty / len(target_pairs)


def gc_outside_penalty(
    gc_content: float,
    gc_min: float,
    gc_max: float,
) -> float:
    """
    计算 GC 含量超出允许区间的归一化平方惩罚。

    如果 GC 在 [gc_min, gc_max] 内，惩罚为 0。
    """
    width = gc_max - gc_min

    if width <= 0:
        raise ValueError("gc_max must be larger than gc_min.")

    if gc_content < gc_min:
        distance = gc_min - gc_content
    elif gc_content > gc_max:
        distance = gc_content - gc_max
    else:
        distance = 0.0

    return (distance / width) ** 2


def gc_center_penalty(
    gc_content: float,
    gc_min: float,
    gc_max: float,
) -> float:
    """
    计算 GC 含量偏离区间中心的弱惩罚。

    这个惩罚不是硬约束，只用于防止搜索长期贴着 GC 边界跑。
    """
    width = gc_max - gc_min

    if width <= 0:
        raise ValueError("gc_max must be larger than gc_min.")

    gc_center = 0.5 * (gc_min + gc_max)

    return ((gc_content - gc_center) / width) ** 2


def count_possible_non_target_pairs(
    sequence_length: int,
    target_pair_set: set[tuple[int, int]],
    min_loop_length: int,
) -> int:
    """
    计算理论上需要检查的非目标配对位置数量。

    min_loop_length 用来避免把距离太近的位置也算作潜在配对。
    对于 i 和 j，要求：
        j - i - 1 >= min_loop_length
    """
    count = 0

    for i in range(sequence_length):
        for j in range(i + min_loop_length + 1, sequence_length):
            pair_position = normalize_pair(i, j)

            if pair_position not in target_pair_set:
                count += 1

    return count


@lru_cache(maxsize=512)
def count_possible_non_target_pairs_for_structure(
    sequence_length: int,
    target_structure: str,
    min_loop_length: int,
) -> int:
    """
    缓存给定目标结构下的理论非目标配对数量。

    这个数量只由序列长度、目标结构和 min_loop_length 决定，
    与具体候选序列无关。MC 搜索中反复计算它会浪费时间。
    """
    target_pair_set = build_target_pair_set(target_structure)

    return count_possible_non_target_pairs(
        sequence_length=sequence_length,
        target_pair_set=target_pair_set,
        min_loop_length=min_loop_length,
    )


def find_competing_pairs(
    sequence: str,
    target_structure: str,
    min_loop_length: int = 3,
) -> list[CompetingPair]:
    """
    寻找所有非目标潜在配对。

    非目标潜在配对的含义：
        1. 这两个位置不属于目标结构中的配对；
        2. 这两个位置的碱基可以形成 RNA 合法配对；
        3. 二者距离不太近，满足最小 loop 长度限制。

    这些配对不一定真的形成，但它们代表竞争结构的可能性。
    """
    sequence = sequence.upper()

    target_pair_set = build_target_pair_set(target_structure)

    competing_pairs = []

    for i in range(len(sequence)):
        for j in range(i + min_loop_length + 1, len(sequence)):
            pair_position = normalize_pair(i, j)

            if pair_position in target_pair_set:
                continue

            base_i = sequence[i]
            base_j = sequence[j]
            pair = (base_i, base_j)

            if pair in VALID_PAIRS:
                competing_pairs.append(
                    CompetingPair(
                        i=i,
                        j=j,
                        base_i=base_i,
                        base_j=base_j,
                        strength=PAIR_COMPETITION_STRENGTH[pair],
                    )
                )

    return competing_pairs


def competing_pair_penalty(
    competing_pairs: list[CompetingPair],
    sequence_length: int,
    target_pair_set: set[tuple[int, int]],
    min_loop_length: int,
    possible_count: int | None = None,
) -> float:
    """
    计算非目标潜在配对惩罚。

    惩罚越大，说明该序列越容易在目标结构之外形成其他配对。

    为了让不同长度的序列可以比较，这里用理论非目标配对位置数量做归一化。
    """
    if possible_count is None:
        possible_count = count_possible_non_target_pairs(
            sequence_length=sequence_length,
            target_pair_set=target_pair_set,
            min_loop_length=min_loop_length,
        )

    if possible_count == 0:
        return 0.0

    total_strength = sum(pair.strength for pair in competing_pairs)

    return total_strength / possible_count


def competing_stack_penalty(
    competing_pairs: list[CompetingPair],
) -> float:
    """
    计算非目标竞争 stem 惩罚。

    如果存在：
        i     pairs with j
        i + 1 pairs with j - 1

    那么这两个非目标配对可以形成连续 stack 的一部分。

    连续非目标 stack 比零散非目标配对更危险，
    因为它更可能形成稳定的竞争 helix。
    """
    if len(competing_pairs) == 0:
        return 0.0

    pair_dict = {
        (pair.i, pair.j): pair
        for pair in competing_pairs
    }

    stack_strength = 0.0

    for pair in competing_pairs:
        next_position = (pair.i + 1, pair.j - 1)

        if next_position in pair_dict:
            next_pair = pair_dict[next_position]

            stack_strength += 0.5 * (pair.strength + next_pair.strength)

    return stack_strength / len(competing_pairs)


def simple_score(
    sequence: str,
    target_structure: str,
    gc_min: float = 0.35,
    gc_max: float = 0.65,
    max_invalid_pairs: int = 0,
    min_loop_length: int = 3,
    lambda_target_pair: float = 1.0,
    lambda_target_type: float = 0.5,
    lambda_competing_pair: float = 1.0,
    lambda_competing_stack: float = 2.0,
    lambda_gc_outside: float = 1.0,
    lambda_gc_center: float = 0.1,
) -> SimpleScoreResult:
    """
    对候选 RNA 序列进行低成本结构竞争代理评分。

    评分由六部分组成：

        1. 目标配对非法比例
        2. 目标配对类型惩罚
        3. 非目标潜在配对惩罚
        4. 非目标竞争 stack 惩罚
        5. GC 含量超界惩罚
        6. GC 含量偏离中心的弱惩罚

    这个分数不是真实热力学自由能。
    它的作用是在不调用 ViennaRNA 的情况下，
    尽量筛掉容易形成竞争结构的候选序列。
    """
    sequence = sequence.upper()

    if len(sequence) != len(target_structure):
        raise ValueError(
            f"Length mismatch: sequence length = {len(sequence)}, "
            f"structure length = {len(target_structure)}"
        )

    check_result = simple_check(
        sequence=sequence,
        target_structure=target_structure,
        gc_min=gc_min,
        gc_max=gc_max,
        max_invalid_pairs=max_invalid_pairs,
    )

    target_pair_set = build_target_pair_set(target_structure)

    raw_target_pair_penalty = target_pair_penalty(
        invalid_pair_count=len(check_result.invalid_pairs),
        total_pairs=check_result.total_pairs,
    )

    raw_target_type_penalty = target_pair_type_penalty(
        sequence=sequence,
        target_structure=target_structure,
    )

    competing_pairs = find_competing_pairs(
        sequence=sequence,
        target_structure=target_structure,
        min_loop_length=min_loop_length,
    )

    possible_non_target_pair_count = count_possible_non_target_pairs_for_structure(
        sequence_length=len(sequence),
        target_structure=target_structure,
        min_loop_length=min_loop_length,
    )

    raw_competing_pair_penalty = competing_pair_penalty(
        competing_pairs=competing_pairs,
        sequence_length=len(sequence),
        target_pair_set=target_pair_set,
        min_loop_length=min_loop_length,
        possible_count=possible_non_target_pair_count,
    )

    raw_competing_stack_penalty = competing_stack_penalty(
        competing_pairs=competing_pairs,
    )

    gc_content = calculate_gc_content(sequence)

    raw_gc_outside_penalty = gc_outside_penalty(
        gc_content=gc_content,
        gc_min=gc_min,
        gc_max=gc_max,
    )

    raw_gc_center_penalty = gc_center_penalty(
        gc_content=gc_content,
        gc_min=gc_min,
        gc_max=gc_max,
    )

    target_pair_score = lambda_target_pair * raw_target_pair_penalty
    target_type_score = lambda_target_type * raw_target_type_penalty
    competing_pair_score = lambda_competing_pair * raw_competing_pair_penalty
    competing_stack_score = lambda_competing_stack * raw_competing_stack_penalty
    gc_outside_score = lambda_gc_outside * raw_gc_outside_penalty
    gc_center_score = lambda_gc_center * raw_gc_center_penalty

    total_score = (
        target_pair_score
        + target_type_score
        + competing_pair_score
        + competing_stack_score
        + gc_outside_score
        + gc_center_score
    )

    components = {
        "target_pair_score": target_pair_score,
        "target_type_score": target_type_score,
        "competing_pair_score": competing_pair_score,
        "competing_stack_score": competing_stack_score,
        "gc_outside_score": gc_outside_score,
        "gc_center_score": gc_center_score,
        "raw_target_pair_penalty": raw_target_pair_penalty,
        "raw_target_type_penalty": raw_target_type_penalty,
        "raw_competing_pair_penalty": raw_competing_pair_penalty,
        "raw_competing_stack_penalty": raw_competing_stack_penalty,
        "raw_gc_outside_penalty": raw_gc_outside_penalty,
        "raw_gc_center_penalty": raw_gc_center_penalty,
        "competing_pair_count": float(len(competing_pairs)),
        "possible_non_target_pair_count": float(possible_non_target_pair_count),
    }

    messages = []

    messages.extend(check_result.messages)

    messages.append(f"Target pair score: {target_pair_score:.6f}")
    messages.append(f"Target pair type score: {target_type_score:.6f}")
    messages.append(f"Competing pair score: {competing_pair_score:.6f}")
    messages.append(f"Competing stack score: {competing_stack_score:.6f}")
    messages.append(f"GC outside score: {gc_outside_score:.6f}")
    messages.append(f"GC center score: {gc_center_score:.6f}")
    messages.append(f"Competing pair count: {len(competing_pairs)}")
    messages.append(f"Total simple score: {total_score:.6f}")

    return SimpleScoreResult(
        sequence=sequence,
        score=total_score,
        passed=check_result.passed,
        components=components,
        check_result=check_result,
        messages=messages,
    )


if __name__ == "__main__":
    target_structure = "(((...)))"

    test_sequences = [
        "GCGAAACGC",
        "AAAAAAUUU",
        "GCAAAACGC",
        "GCUAAAGGC",
    ]

    for sequence in test_sequences:
        result = simple_score(
            sequence=sequence,
            target_structure=target_structure,
            gc_min=0.30,
            gc_max=0.75,
        )

        print("=" * 50)
        print("Sequence:", result.sequence)
        print("Target structure:", target_structure)
        print("Passed simple check:", result.passed)
        print("Simple score:", f"{result.score:.6f}")
        print("Score components:")

        for key, value in result.components.items():
            print(f"  {key}: {value:.6f}")

        print("Messages:")

        for message in result.messages:
            print("  -", message)
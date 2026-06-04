from __future__ import annotations

import random

from simple_ck import parse_dot_bracket, simple_check


BASES = ("A", "U", "G", "C")

VALID_PAIRS = (
    ("G", "C"),
    ("C", "G"),
    ("A", "U"),
    ("U", "A"),
    ("G", "U"),
    ("U", "G"),
)


def build_pair_map(target_structure: str) -> dict[int, int]:
    """
    根据 dot-bracket 结构建立配对位置映射。

    例如：
        target_structure = "(((...)))"

    parse_dot_bracket 会得到：
        [(2, 6), (1, 7), (0, 8)]

    build_pair_map 会得到：
        {
            2: 6,
            6: 2,
            1: 7,
            7: 1,
            0: 8,
            8: 0,
        }

    这样我们以后只要知道一个位置 i，
    就能立刻知道它的配对位置 j。
    """
    pairs = parse_dot_bracket(target_structure)

    pair_map = {}

    for i, j in pairs:
        pair_map[i] = j
        pair_map[j] = i

    return pair_map


def get_unpaired_positions(target_structure: str) -> list[int]:
    """
    返回目标结构中的非配对位置。
    """
    pair_map = build_pair_map(target_structure)
    paired_positions = set(pair_map.keys())

    return [
        i for i in range(len(target_structure))
        if i not in paired_positions
    ]


def generate_raw_sequence(target_structure: str, rng=random) -> str:
    """
    根据目标结构随机生成一个 RNA 序列。

    这个函数只保证：
        目标结构中的配对位置是合法配对。

    但它不保证：
        GC 含量一定合适。

    所以后面还需要 simple_check() 检查。
    """
    pairs = parse_dot_bracket(target_structure)

    sequence = [""] * len(target_structure)

    # 先处理配对区域
    for i, j in pairs:
        base_i, base_j = rng.choice(VALID_PAIRS)

        sequence[i] = base_i
        sequence[j] = base_j

    # 再处理非配对区域，也就是 dot 的地方
    for i, char in enumerate(target_structure):
        if char == ".":
            sequence[i] = rng.choice(BASES)

    return "".join(sequence)


def generate_initial_sequence(
    target_structure: str,
    gc_min: float = 0.35,
    gc_max: float = 0.65,
    max_tries: int = 1000,
    rng=random,
) -> str:
    """
    生成一个能通过 simple_check() 的初始序列。

    做法：
        1. generate_raw_sequence() 随机生成序列
        2. simple_check() 检查
        3. 如果通过，就返回
        4. 如果不通过，就重新生成
        5. 最多尝试 max_tries 次

    这个函数的意义：
        给后面的 Monte Carlo 搜索提供一个合法起点。
    """
    for _ in range(max_tries):
        sequence = generate_raw_sequence(target_structure, rng=rng)

        result = simple_check(
            sequence=sequence,
            target_structure=target_structure,
            gc_min=gc_min,
            gc_max=gc_max,
        )

        if result.passed:
            return sequence

    raise RuntimeError(
        "Failed to generate a valid initial sequence. "
        "Try relaxing gc_min/gc_max or increasing max_tries."
    )


def mutate_unpaired_position(
    sequence: str,
    unpaired_positions: list[int],
    rng=random,
) -> str:
    """
    随机突变一个非配对位置。

    例如：
        sequence = "GCGAAACGC"
        target   = "(((...)))"

    非配对位置是：
        3, 4, 5

    如果随机选中位置 4，
    原来是 A，
    可以突变成 U/G/C 中的一个。
    """
    if not unpaired_positions:
        raise ValueError("No unpaired position found.")

    sequence_list = list(sequence)

    pos = rng.choice(unpaired_positions)

    old_base = sequence_list[pos]

    candidate_bases = [base for base in BASES if base != old_base]

    new_base = rng.choice(candidate_bases)

    sequence_list[pos] = new_base

    return "".join(sequence_list)


def mutate_paired_position(
    sequence: str,
    pair_map: dict[int, int],
    rng=random,
) -> str:
    """
    随机突变一个配对位置。

    注意：
        对 stem 区域，不能只突变一个碱基。
        因为只突变一个碱基很容易破坏配对。

    所以这里的做法是：
        如果选中了某个配对位置 i，
        找到它的搭档 j，
        然后把 i-j 这一整对替换成另一个合法配对。

    例如：
        原来是 G-C
        可以变成 A-U、C-G、G-U 等。
    """
    if not pair_map:
        raise ValueError("No paired position found.")

    sequence_list = list(sequence)

    i = rng.choice(list(pair_map.keys()))
    j = pair_map[i]

    # 统一让 i < j，方便处理和理解
    if i > j:
        i, j = j, i

    old_pair = (sequence_list[i], sequence_list[j])

    candidate_pairs = [pair for pair in VALID_PAIRS if pair != old_pair]

    new_base_i, new_base_j = rng.choice(candidate_pairs)

    sequence_list[i] = new_base_i
    sequence_list[j] = new_base_j

    return "".join(sequence_list)


def mutate_single_paired_base(
    sequence: str,
    pair_map: dict[int, int],
    rng=random,
) -> str:
    """
    随机突变 stem 区域中的单侧碱基。

    这类突变故意不保证目标配对仍然合法。
    它的作用是让第二层搜索可以经过“临时破坏配对”的中间态，
    从而跳出第一层只能在合法配对之间替换的局部限制。

    例如：
        原来某一对是 G-C。
        单侧突变可能把左侧 G 改成 A，得到 A-C。
        这一步会被 simple_score 的 target_pair_penalty 惩罚，
        但后续另一次突变可能把 C 改成 U，形成 A-U。
    """
    if not pair_map:
        raise ValueError("No paired position found.")

    sequence_list = list(sequence)

    pos = rng.choice(list(pair_map.keys()))
    old_base = sequence_list[pos]
    candidate_bases = [base for base in BASES if base != old_base]

    sequence_list[pos] = rng.choice(candidate_bases)

    return "".join(sequence_list)


def choose_weighted_action(
    actions: list[tuple[str, float]],
    rng=random,
) -> str:
    """
    从带权重的动作列表中随机选择一个动作。

    actions 中每个元素形如：
        ("paired", 0.5)

    权重不需要归一化，但必须至少有一个正权重。
    """
    positive_actions = [
        (name, weight) for name, weight in actions
        if weight > 0.0
    ]

    if not positive_actions:
        raise ValueError("At least one mutation action must have positive weight.")

    total_weight = sum(weight for _, weight in positive_actions)
    threshold = rng.random() * total_weight

    cumulative = 0.0

    for name, weight in positive_actions:
        cumulative += weight

        if threshold <= cumulative:
            return name

    return positive_actions[-1][0]


def mutate_sequence(
    sequence: str,
    target_structure: str,
    p_pair_mutation: float = 0.5,
    p_asymmetric_pair_mutation: float = 0.0,
    rng=random,
) -> str:
    """
    对 RNA 序列做一次随机突变。

    目前有三类突变：

    第一类：
        突变非配对区域的一个碱基。

    第二类：
        对 stem 区域的一整对碱基做“对称突变”，
        突变后仍然保持目标配对合法。

    第三类：
        对 stem 区域中的单侧碱基做“非对称突变”，
        突变后可能临时破坏目标配对。
        这类突变主要给第二层搜索使用。

    参数：
        p_pair_mutation:
            对称 stem 配对突变的概率权重。

        p_asymmetric_pair_mutation:
            单侧 stem 突变的概率权重。
            默认是 0，保持和旧版本完全兼容。

    说明：
        当结构中同时存在 paired 和 unpaired 位置时，
        非配对突变的权重为：
            1 - p_pair_mutation - p_asymmetric_pair_mutation

        因此这两个概率之和不能超过 1。
    """
    if len(sequence) != len(target_structure):
        raise ValueError(
            f"Length mismatch: sequence length = {len(sequence)}, "
            f"structure length = {len(target_structure)}"
        )

    if not 0.0 <= p_pair_mutation <= 1.0:
        raise ValueError("p_pair_mutation must be between 0 and 1.")

    if not 0.0 <= p_asymmetric_pair_mutation <= 1.0:
        raise ValueError("p_asymmetric_pair_mutation must be between 0 and 1.")

    pair_map = build_pair_map(target_structure)
    unpaired_positions = get_unpaired_positions(target_structure)

    can_mutate_pair = len(pair_map) > 0
    can_mutate_unpaired = len(unpaired_positions) > 0

    if not can_mutate_pair and not can_mutate_unpaired:
        raise ValueError("No mutable position found.")

    if can_mutate_pair and can_mutate_unpaired:
        unpaired_weight = 1.0 - p_pair_mutation - p_asymmetric_pair_mutation

        if unpaired_weight < 0.0:
            raise ValueError(
                "p_pair_mutation + p_asymmetric_pair_mutation must not exceed 1 "
                "when both paired and unpaired positions exist."
            )

        action = choose_weighted_action(
            actions=[
                ("paired", p_pair_mutation),
                ("asymmetric", p_asymmetric_pair_mutation),
                ("unpaired", unpaired_weight),
            ],
            rng=rng,
        )

    elif can_mutate_pair:
        # 如果没有 loop 区域，就只在 stem 区域突变。
        # 这里把两个 stem 权重归一化使用。
        if p_pair_mutation == 0.0 and p_asymmetric_pair_mutation == 0.0:
            action = "paired"
        else:
            action = choose_weighted_action(
                actions=[
                    ("paired", p_pair_mutation),
                    ("asymmetric", p_asymmetric_pair_mutation),
                ],
                rng=rng,
            )

    else:
        action = "unpaired"

    if action == "paired":
        return mutate_paired_position(sequence, pair_map, rng=rng)

    if action == "asymmetric":
        return mutate_single_paired_base(sequence, pair_map, rng=rng)

    return mutate_unpaired_position(sequence, unpaired_positions, rng=rng)


if __name__ == "__main__":
    target_structure = "(...((.((.(...).)..))))"

    rng = random.Random(42)

    sequence = generate_initial_sequence(
        target_structure=target_structure,
        gc_min=0.30,
        gc_max=0.75,
        rng=rng,
    )

    print("Initial sequence:")
    print(sequence)
    print(target_structure)

    print()

    for step in range(10):
        new_sequence = mutate_sequence(
            sequence=sequence,
            target_structure=target_structure,
            p_pair_mutation=0.45,
            p_asymmetric_pair_mutation=0.20,
            rng=rng,
        )

        result = simple_check(
            sequence=new_sequence,
            target_structure=target_structure,
            gc_min=0.30,
            gc_max=0.75,
        )

        print(f"Step {step + 1}")
        print("old:", sequence)
        print("new:", new_sequence)
        print("passed:", result.passed)
        print("reasons:", result.messages)
        print()

        sequence = new_sequence
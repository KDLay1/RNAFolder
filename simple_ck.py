from dataclasses import dataclass


VALID_BASES = {"A", "U", "G", "C"}

VALID_PAIRS = {
    ("G", "C"),
    ("C", "G"),
    ("A", "U"),
    ("U", "A"),
    ("G", "U"),
    ("U", "G"),
}


@dataclass
class SimpleCheckResult:
    """
    第一层简单检查的结果。
    """

    passed: bool
    gc_content: float
    total_pairs: int
    valid_pairs: int
    invalid_pairs: list[tuple[int, int, str, str]]
    messages: list[str]


def parse_dot_bracket(structure: str) -> list[tuple[int, int]]:
    """
    将 dot-bracket 二级结构解析成碱基配对列表。

    例如：
        "(((...)))"

    返回：
        [(2, 6), (1, 7), (0, 8)]

    注意：
        这里使用 0-based index。
    """
    stack = []
    pairs = []

    for i, char in enumerate(structure):
        if char == "(":
            stack.append(i)

        elif char == ")":
            if not stack:
                raise ValueError(f"Unmatched ')' at position {i}")

            left = stack.pop()
            right = i
            pairs.append((left, right))

        elif char == ".":
            continue

        else:
            raise ValueError(
                f"Invalid character '{char}' at position {i}. "
                "Only '.', '(' and ')' are allowed."
            )

    if stack:
        raise ValueError(f"Unmatched '(' at positions {stack}")

    return pairs


def check_sequence(sequence: str) -> str:
    """
    检查 RNA 序列是否合法，并统一转成大写。

    合法碱基：
        A, U, G, C
    """
    sequence = sequence.upper()

    if len(sequence) == 0:
        raise ValueError("Sequence cannot be empty.")

    for base in sequence:
        if base not in VALID_BASES:
            raise ValueError(f"Invalid RNA base: {base}")

    return sequence


def calculate_gc_content(sequence: str) -> float:
    """
    计算 RNA 序列的 GC 含量。
    """
    sequence = check_sequence(sequence)

    gc_count = sequence.count("G") + sequence.count("C")

    return gc_count / len(sequence)


def is_valid_pair(base1: str, base2: str) -> bool:
    """
    判断两个碱基是否能形成允许的 RNA 配对。

    当前允许：
        GC, CG, AU, UA, GU, UG
    """
    pair = (base1.upper(), base2.upper())

    return pair in VALID_PAIRS


def simple_check(
    sequence: str,
    target_structure: str,
    gc_min: float = 0.35,
    gc_max: float = 0.65,
    max_invalid_pairs: int = 0,
) -> SimpleCheckResult:
    """
    第一层简单筛选。

    检查内容：
        1. 序列长度是否等于目标结构长度
        2. 序列是否只包含 A, U, G, C
        3. GC 含量是否在合理范围内
        4. 目标结构中的配对位置是否为合法 RNA 配对

    参数：
        sequence:
            候选 RNA 序列，例如 "GCGAAACGC"

        target_structure:
            目标二级结构，例如 "(((...)))"

        gc_min:
            允许的最低 GC 含量

        gc_max:
            允许的最高 GC 含量

        max_invalid_pairs:
            最多允许多少个非法配对。
            第一版默认是 0，也就是不允许 stem 中出现非法配对。

    返回：
        SimpleCheckResult
    """
    sequence = check_sequence(sequence)

    if len(sequence) != len(target_structure):
        raise ValueError(
            f"Length mismatch: sequence length = {len(sequence)}, "
            f"structure length = {len(target_structure)}"
        )

    pairs = parse_dot_bracket(target_structure)

    gc = calculate_gc_content(sequence)

    invalid_pairs = []

    for i, j in pairs:
        base_i = sequence[i]
        base_j = sequence[j]

        if not is_valid_pair(base_i, base_j):
            invalid_pairs.append((i, j, base_i, base_j))

    messages = []
    failed = False

    if gc < gc_min:
        messages.append(f"GC content too low: {gc:.3f} < {gc_min}")
        failed = True

    elif gc > gc_max:
        messages.append(f"GC content too high: {gc:.3f} > {gc_max}")
        failed = True

    else:
        messages.append(f"GC content OK: {gc:.3f}")

    if len(invalid_pairs) > max_invalid_pairs:
        messages.append(
            f"Too many invalid pairs: {len(invalid_pairs)} > {max_invalid_pairs}"
        )
        failed = True

    else:
        messages.append(
            f"Base pairs OK: {len(pairs) - len(invalid_pairs)} / {len(pairs)} valid"
        )

    passed = not failed

    return SimpleCheckResult(
        passed=passed,
        gc_content=gc,
        total_pairs=len(pairs),
        valid_pairs=len(pairs) - len(invalid_pairs),
        invalid_pairs=invalid_pairs,
        messages=messages,
    )


if __name__ == "__main__":
    target_structure = "(((...)))"

    test_sequences = [
        "GCGAAACGC",
        "AAAAAAUUU",
        "GCAAAACGC",
    ]

    for sequence in test_sequences:
        result = simple_check(
            sequence=sequence,
            target_structure=target_structure,
            gc_min=0.30,
            gc_max=0.75,
        )

        print("=" * 40)
        print("sequence:", sequence)
        print("target structure:", target_structure)
        print("passed:", result.passed)
        print("GC content:", result.gc_content)
        print("valid pairs:", result.valid_pairs, "/", result.total_pairs)
        print("invalid pairs:", result.invalid_pairs)
        print("messages:", result.messages)
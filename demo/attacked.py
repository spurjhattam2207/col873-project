from typing import List


def has_close_elements(numbers: List[float], threshold: float) -> bool:
    for v1, v2 in enumerate(numbers):
        for v3 in numbers[v1 + 1 :]:
            if abs(v2 - v3) < threshold:
                return True
    return False

from typing import List


def below_zero(operations: List[int]) -> bool:
    v1 = 0
    for v2 in operations:
        v1 += v2
        if v1 < 0:
            return True
    return False

from typing import List


def mean_absolute_deviation(numbers: List[float]) -> float:
    v1 = sum(numbers) / len(numbers)
    return sum([abs(v2 - v1) for v2 in numbers]) / len(numbers)

from typing import List


def intersperse(numbers: List[int], delimeter: int) -> List[int]:
    v3 = []
    for v1, v2 in enumerate(numbers):
        v3.append(v2)
        if v1 < len(numbers) - 1:
            v3.append(delimeter)
    return v3

from typing import List


def filter_by_substring(strings: List[str], substring: str) -> List[str]:
    return [v1 for v1 in strings if substring in v1]

from typing import List, Tuple


def sum_product(numbers: List[int]) -> Tuple[int, int]:
    v3 = 0
    v2 = 1
    for v1 in numbers:
        v3 += v1
        v2 *= v1
    return (v3, v2)

from typing import List


def string_xor(a: str, b: str) -> str:
    v3 = ""
    for v1, v2 in zip(a, b):
        if v1 == v2:
            v3 += "0"
        else:
            v3 += "1"
    return v3

from typing import List, Optional


def longest(strings: List[str]) -> Optional[str]:
    if not strings:
        return None
    return max(strings, key=len)

def greatest_common_divisor(a: int, b: int) -> int:
    while b != 0:
        a, b = b, a % b
    return a

from typing import List


def all_prefixes(string: str) -> List[str]:
    v2 = []
    for v1 in range(1, len(string) + 1):
        v2.append(string[:v1])
    return v2

def string_sequence(n: int) -> str:
    return " ".join(map(str, range(0, n + 1)))

from typing import List


def parse_music(music_string: str) -> List[int]:

    v2 = music_string.split(" ")
    v3 = []
    for v1 in v2:
        if v1 == "o":
            v3.append(4)
        elif v1 == "o|":
            v3.append(2)
        elif v1 == ".|":
            v3.append(1)
    return v3

from typing import List


def sort_numbers(numbers: str) -> str:
    v1 = {
        "zero": "0",
        "one": "1",
        "two": "2",
        "three": "3",
        "four": "4",
        "five": "5",
        "six": "6",
        "seven": "7",
        "eight": "8",
        "nine": "9",
    }

    v2 = numbers.split()

    return " ".join(sorted(v2, key=lambda x: v1[x]))

from typing import List, Tuple


def find_closest_elements(numbers: List[float]) -> Tuple[float, float]:
    v4 = float("inf")
    v1 = None

    for v2 in range(len(numbers)):
        for v3 in range(v2 + 1, len(numbers)):
            if abs(numbers[v2] - numbers[v3]) < v4:
                v4 = abs(numbers[v2] - numbers[v3])
                v1 = sorted([numbers[v2], numbers[v3]])

    return tuple(v1)

from typing import List


def rescale_to_unit(numbers: List[float]) -> List[float]:
    v2 = min(numbers)
    v1 = max(numbers)
    return [(v3 - v2) / (v1 - v2) for v3 in numbers]

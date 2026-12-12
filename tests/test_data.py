"""Unit tests for deterministic GSM8K and ARC-Challenge answer parsers and graders."""

import pytest

from src.data import (
    extract_last_boxed,
    grade_arc,
    grade_gsm8k,
    parse_arc_answer,
    parse_gsm8k_answer,
)


@pytest.mark.parametrize(
    "text,expected",
    [
        # 1. Standard integer in \boxed
        (r"So the total is 14 + 28 = 42. \boxed{42}", "42"),
        # 2. Negative number
        (r"The temperature dropped to \boxed{-17.5} degrees.", "-17.5"),
        # 3. Thousands commas and dollar sign
        (r"Total profit is \boxed{\$1,234,567.89}.", "1234567.89"),
        # 4. Multiple \boxed expressions -> take the last one
        (r"First step gives \boxed{10}, wait that was wrong, actually \boxed{25}.", "25"),
        # 5. LaTeX \frac inside \boxed
        (r"Therefore the ratio is \boxed{\frac{3}{4}}.", "0.75"),
        # 6. Negative \dfrac inside \boxed
        (r"We get \boxed{-\dfrac{5}{2}}.", "-2.5"),
        # 7. \text wrapper with units inside \boxed
        (r"Hence \boxed{\text{120 apples}}.", "120"),
        # 8. Percentage inside \boxed
        (r"The discount rate is \boxed{15\%}.", "15"),
        # 9. Equation inside \boxed
        (r"Solving for x gives \boxed{x = 84}.", "84"),
        # 10. GSM8K gold format with ####
        ("Step 1: 5 * 4 = 20.\n#### 20", "20"),
        # 11. Fallback 'Final Answer:' with currency and commas
        ("First we sum 900 and 350.\nFinal Answer: $1,250", "1250"),
        # 12. Fallback 'The answer is' with trailing period
        ("After dividing 100 by 8, the answer is 12.5.", "12.5"),
        # 13. Multiple numbers in text, boxed picks the right one
        (r"Out of 100 students, 30 left and 70 stayed. \boxed{70}", "70"),
        # 14. Zero value
        (r"Nothing remains, so \boxed{0}.", "0"),
        # 15. Plain fraction in boxed
        (r"Result: \boxed{9/2}", "4.5"),
        # 16. Decimal with trailing zeros
        (r"Total cost is \boxed{3.50}.", "3.5"),
        # 17. Unboxed last number fallback
        ("We compute 6 * 7 = 42", "42"),
        # 18. Empty string
        ("", None),
    ],
)
def test_parse_gsm8k_answer(text, expected):
    assert parse_gsm8k_answer(text) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        # 1. Standard letter in \boxed
        (r"Option B is supported by the evidence. \boxed{B}", "B"),
        # 2. Lowercase letter inside \boxed
        (r"Therefore \boxed{c}.", "C"),
        # 3. Numeric label inside \boxed normalized to letter
        (r"The best choice is \boxed{4}.", "D"),
        # 4. \text{Option A} inside \boxed
        (r"Thus \boxed{\text{Option A}}.", "A"),
        # 5. Letter with choice text inside \boxed
        (r"So \boxed{D. Gravity pulls objects downward}.", "D"),
        # 6. Multiple \boxed -> takes last revised choice
        (r"Initially I thought \boxed{A}, but actually \boxed{C}.", "C"),
        # 7. Fallback 'Final Answer: (B)'
        ("Comparing A, B, C, and D.\nFinal Answer: (B)", "B"),
        # 8. Fallback 'The correct answer is **D**'
        ("Because mammals are warm-blooded, the correct answer is **D**.", "D"),
        # 9. Fallback numeric answer after 'Answer:'
        ("Answer: 2", "B"),
        # 10. Choice E support
        (r"All five options considered: \boxed{E}", "E"),
        # 11. Single letter on final line
        ("Evaluating options...\nA", "A"),
        # 12. Empty string
        ("", None),
    ],
)
def test_parse_arc_answer(text, expected):
    assert parse_arc_answer(text) == expected


def test_grade_gsm8k_tolerance():
    assert grade_gsm8k("42.000001", "42")
    assert grade_gsm8k("0.75", r"\frac{3}{4}")
    assert not grade_gsm8k("42.01", "42")
    assert not grade_gsm8k(None, "42")


def test_grade_arc_normalization():
    assert grade_arc("b", "B")
    assert grade_arc("3", "C")
    assert not grade_arc("A", "C")
    assert not grade_arc(None, "A")


def test_extract_last_boxed_nested_braces():
    assert extract_last_boxed(r"Step 1 \boxed{1} then \boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    assert extract_last_boxed(r"Truncated right at \boxed{") is None
    assert extract_last_boxed(r"Truncated with value \boxed{42") == "42"

"""Data loading, leak-free splitting, and deterministic answer parsing for GSM8K & ARC-Challenge."""

from __future__ import annotations

import math
import random
import re
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any

from datasets import load_dataset

NUMERIC_TO_LETTER = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
VALID_ARC_LETTERS = ("A", "B", "C", "D", "E")


@dataclass(frozen=True)
class Problem:
    problem_id: str
    dataset: str  # "gsm8k" or "arc_challenge"
    split: str  # "mlp_train", "mlp_val", or "test"
    question: str
    ground_truth: str
    choices: list[tuple[str, str]] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_arc_label(label: str) -> str | None:
    """Normalize ARC choice labels (A-E or 1-5) to uppercase A-E."""
    cleaned = label.strip().upper()
    if cleaned in NUMERIC_TO_LETTER:
        return NUMERIC_TO_LETTER[cleaned]
    if cleaned in VALID_ARC_LETTERS:
        return cleaned
    return None


def extract_last_boxed(text: str) -> str | None:
    """Extract the content of the last balanced \\boxed{...} expression."""
    if not text:
        return None
    marker = "\\boxed{"
    idx = text.rfind(marker)
    if idx == -1:
        # Also tolerate \\fbox{...}
        marker = "\\fbox{"
        idx = text.rfind(marker)
        if idx == -1:
            return None

    start = idx + len(marker)
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1

    if depth != 0:
        # Unclosed brace: return remainder up to newline
        lines = text[start:].splitlines()
        remainder = lines[0].strip() if lines else ""
        return remainder if remainder else None

    return text[start : pos - 1].strip()


def _strip_latex_wrappers(s: str) -> str:
    """Remove common LaTeX wrappers like \\text{...}, \\mathrm{...}, $, \\,."""
    s = s.strip()
    # Unwrap \text{...}, \textbf{...}, \mathrm{...}, \mathbf{...}
    prev = None
    while prev != s:
        prev = s
        s = re.sub(
            r"\\(?:text|textbf|mathrm|mathbf|mathit|operatorname)\s*\{([^{}]*)\}",
            r"\1",
            s,
        )
    # Remove \left, \right, \, , \; , \! , \: , ~
    s = re.sub(r"\\(?:left|right|,|;|!|:|\s)", "", s)
    s = s.replace("$", "").replace("£", "").replace("€", "").replace("¥", "")
    s = s.replace("\\%", "").replace("%", "")
    s = s.strip()
    return s


def _parse_numeric_string(raw: str) -> float | None:
    """Parse a clean or lightly decorated numeric string (including LaTeX fractions) into float."""
    if not raw:
        return None

    s = _strip_latex_wrappers(raw)
    # Remove trailing sentence punctuation
    s = s.rstrip(".,;:!?")

    # Handle LaTeX fractions: \frac{a}{b}, \dfrac{a}{b}, \tfrac{a}{b}
    frac_match = re.fullmatch(
        r"([+-]?)\s*\\[dt]?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}",
        s,
    )
    if frac_match:
        sign_str, num_str, den_str = frac_match.groups()
        num = _parse_numeric_string(num_str)
        den = _parse_numeric_string(den_str)
        if num is not None and den is not None and den != 0:
            val = num / den
            return -val if sign_str == "-" else val

    # Handle mixed or simple numeric fraction like "3/4" or "-5/2"
    plain_frac = re.fullmatch(r"([+-]?\d+(?:,\d{3})*)\s*/\s*(\d+(?:,\d{3})*)", s)
    if plain_frac:
        num_s = plain_frac.group(1).replace(",", "")
        den_s = plain_frac.group(2).replace(",", "")
        if int(den_s) != 0:
            return float(Fraction(int(num_s), int(den_s)))

    # Handle simple equation inside boxed, e.g., "x = 42" -> take RHS
    if "=" in s:
        rhs = s.split("=")[-1].strip()
        val = _parse_numeric_string(rhs)
        if val is not None:
            return val

    # Direct float after removing thousands commas
    no_commas = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    try:
        val = float(no_commas)
        if math.isfinite(val):
            return val
    except ValueError:
        pass

    # Extract last number inside the expression (e.g. "42 apples" or "$1,250.50 dollars")
    # Also check embedded \frac inside string
    embedded_frac = list(
        re.finditer(r"([+-]?)\s*\\[dt]?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", s)
    )
    if embedded_frac:
        m = embedded_frac[-1]
        num = _parse_numeric_string(m.group(2))
        den = _parse_numeric_string(m.group(3))
        if num is not None and den is not None and den != 0:
            val = num / den
            return -val if m.group(1) == "-" else val

    num_matches = re.findall(
        r"(?<![A-Za-z0-9_])([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)",
        s,
    )
    if num_matches:
        candidate = num_matches[-1].replace(",", "")
        try:
            val = float(candidate)
            if math.isfinite(val):
                return val
        except ValueError:
            return None

    return None


def format_canonical_number(val: float) -> str:
    """Format a float canonically for storage and display."""
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.10g}"


def parse_gsm8k_answer(text: str) -> str | None:
    """Deterministically extract a canonical numeric string from model output or GSM8K gold."""
    if not text or not text.strip():
        return None

    # 1. Primary: last \boxed{...}
    boxed = extract_last_boxed(text)
    if boxed is not None:
        val = _parse_numeric_string(boxed)
        if val is not None:
            return format_canonical_number(val)

    # 2. Fallback: GSM8K '#### <answer>' marker
    hash_matches = re.findall(r"####\s*(.+)", text)
    if hash_matches:
        val = _parse_numeric_string(hash_matches[-1].strip())
        if val is not None:
            return format_canonical_number(val)

    # 3. Fallback: explicit 'Final Answer:' / 'The answer is' phrasing
    explicit_patterns = [
        r"(?i)final\s+answer\s*(?:is|:)\s*([^\n]+)",
        r"(?i)(?:the\s+)?answer\s*(?:is|:)\s*([^\n]+)",
    ]
    for pat in explicit_patterns:
        matches = re.findall(pat, text)
        if matches:
            val = _parse_numeric_string(matches[-1])
            if val is not None:
                return format_canonical_number(val)

    # 4. Last-resort fallback: last number in the response
    val = _parse_numeric_string(text)
    if val is not None:
        return format_canonical_number(val)

    return None


def _extract_arc_letter_from_span(span: str) -> str | None:
    """Extract a single ARC choice letter (A-E) from a short answer span."""
    if not span:
        return None
    s = _strip_latex_wrappers(span).strip()
    # Strip enclosing parentheses/brackets/quotes/asterisks
    s = s.strip("()[]\"'*`.,:; ")

    direct = normalize_arc_label(s)
    if direct is not None:
        return direct

    # Pattern like "Option B", "Choice C", "Answer: D", "(A)", "B. Photosynthesis"
    m = re.match(
        r"(?i)^(?:option|choice|answer|letter)?\s*[:\-]?\s*\(?([A-E1-5])\)?(?:\s*[.):,\-].*)?$",
        s,
    )
    if m:
        return normalize_arc_label(m.group(1))

    # Standalone letter token inside short span
    tokens = re.findall(r"\b([A-E])\b", s.upper())
    if len(tokens) == 1:
        return tokens[0]

    return None


def parse_arc_answer(text: str) -> str | None:
    """Deterministically extract an ARC-Challenge choice letter (A-E) from model output."""
    if not text or not text.strip():
        return None

    # 1. Primary: last \boxed{...}
    boxed = extract_last_boxed(text)
    if boxed is not None:
        letter = _extract_arc_letter_from_span(boxed)
        if letter is not None:
            return letter

    # 2. Fallback: explicit answer declaration
    explicit_patterns = [
        r"(?i)final\s+answer\s*(?:is|:)\s*\**\s*\(?([A-E1-5])\)?\b",
        r"(?i)(?:the\s+)?(?:correct\s+)?(?:answer|choice|option)\s*(?:is|:)\s*\**\s*\(?([A-E1-5])\)?\b",
    ]
    for pat in explicit_patterns:
        matches = re.findall(pat, text)
        if matches:
            letter = normalize_arc_label(matches[-1])
            if letter is not None:
                return letter

    # 3. Last-resort fallback: check last non-empty line for a clean option letter
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        last_line = lines[-1]
        letter = _extract_arc_letter_from_span(last_line)
        if letter is not None:
            return letter

    return None


def parse_answer(text: str, dataset: str) -> str | None:
    if dataset == "gsm8k":
        return parse_gsm8k_answer(text)
    if dataset == "arc_challenge":
        return parse_arc_answer(text)
    raise ValueError(f"Unknown dataset: {dataset}")


def grade_gsm8k(pred: str | float | None, ground_truth: str | float, tol: float = 1e-5) -> bool:
    if pred is None:
        return False
    pred_val = float(pred) if isinstance(pred, (int, float)) else _parse_numeric_string(str(pred))
    gt_val = (
        float(ground_truth)
        if isinstance(ground_truth, (int, float))
        else _parse_numeric_string(str(ground_truth))
    )
    if pred_val is None or gt_val is None:
        return False
    return abs(pred_val - gt_val) <= tol


def grade_arc(pred: str | None, ground_truth: str) -> bool:
    if pred is None:
        return False
    p = normalize_arc_label(pred)
    g = normalize_arc_label(ground_truth)
    return p is not None and g is not None and p == g


def grade_answer(pred: str | None, ground_truth: str, dataset: str) -> bool:
    if dataset == "gsm8k":
        return grade_gsm8k(pred, ground_truth)
    if dataset == "arc_challenge":
        return grade_arc(pred, ground_truth)
    raise ValueError(f"Unknown dataset: {dataset}")


def _build_gsm8k_problem(row: dict[str, Any], idx: int, split: str) -> Problem:
    gt = parse_gsm8k_answer(row["answer"])
    if gt is None:
        raise ValueError(f"Failed to parse GSM8K ground truth at idx={idx}: {row['answer']!r}")
    return Problem(
        problem_id=f"gsm8k_{split}_{idx}",
        dataset="gsm8k",
        split=split,
        question=row["question"].strip(),
        ground_truth=gt,
        choices=None,
    )


def _build_arc_problem(row: dict[str, Any], idx: int, split: str) -> Problem:
    raw_labels = row["choices"]["label"]
    raw_texts = row["choices"]["text"]
    choices: list[tuple[str, str]] = []
    for lbl, txt in zip(raw_labels, raw_texts):
        norm_lbl = normalize_arc_label(str(lbl))
        if norm_lbl is None:
            raise ValueError(f"Unexpected ARC choice label {lbl!r} in {row['id']}")
        choices.append((norm_lbl, str(txt).strip()))

    gt = normalize_arc_label(str(row["answerKey"]))
    if gt is None:
        raise ValueError(f"Unexpected ARC answerKey {row['answerKey']!r} in {row['id']}")

    return Problem(
        problem_id=f"arc_{split}_{row['id']}",
        dataset="arc_challenge",
        split=split,
        question=row["question"].strip(),
        ground_truth=gt,
        choices=choices,
    )


def load_splits(
    test_per_dataset: int = 250,
    train_val_per_dataset: int = 500,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> dict[str, list[Problem]]:
    """Load strict leak-free mlp_train, mlp_val, and test splits from GSM8K & ARC-Challenge."""
    gsm8k = load_dataset("openai/gsm8k", "main")
    arc = load_dataset("allenai/ai2_arc", "ARC-Challenge")

    rng = random.Random(seed)

    # --- Held-out Test Split (strictly from HF 'test' splits) ---
    gsm_test_indices = sorted(rng.sample(range(len(gsm8k["test"])), test_per_dataset))
    arc_test_indices = sorted(rng.sample(range(len(arc["test"])), test_per_dataset))

    test_problems = [
        _build_gsm8k_problem(gsm8k["test"][i], i, "test") for i in gsm_test_indices
    ] + [
        _build_arc_problem(arc["test"][i], i, "test") for i in arc_test_indices
    ]

    # --- Train / Val Split (strictly from HF 'train' splits, stratified 50/50 by dataset) ---
    gsm_tv_indices = rng.sample(range(len(gsm8k["train"])), train_val_per_dataset)
    arc_tv_indices = rng.sample(range(len(arc["train"])), train_val_per_dataset)

    n_val_per_ds = int(round(train_val_per_dataset * val_fraction))
    n_train_per_ds = train_val_per_dataset - n_val_per_ds

    mlp_train = [
        _build_gsm8k_problem(gsm8k["train"][i], i, "mlp_train")
        for i in gsm_tv_indices[:n_train_per_ds]
    ] + [
        _build_arc_problem(arc["train"][i], i, "mlp_train")
        for i in arc_tv_indices[:n_train_per_ds]
    ]

    mlp_val = [
        _build_gsm8k_problem(gsm8k["train"][i], i, "mlp_val")
        for i in gsm_tv_indices[n_train_per_ds:]
    ] + [
        _build_arc_problem(arc["train"][i], i, "mlp_val")
        for i in arc_tv_indices[n_train_per_ds:]
    ]

    # Deterministic shuffle within each split
    rng.shuffle(mlp_train)
    rng.shuffle(mlp_val)
    rng.shuffle(test_problems)

    return {
        "mlp_train": mlp_train,
        "mlp_val": mlp_val,
        "test": test_problems,
    }

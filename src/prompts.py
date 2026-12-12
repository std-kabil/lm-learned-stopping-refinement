"""Prompt templates for Step 0 (initial solve) and Steps 1-3 (self-refinement)."""

from __future__ import annotations

from src.data import Problem


def format_problem_text(problem: Problem) -> str:
    """Format problem question (and multiple-choice options for ARC-Challenge)."""
    if problem.dataset == "arc_challenge" and problem.choices:
        choice_lines = "\n".join(f"{label}. {text}" for label, text in problem.choices)
        return f"{problem.question}\n\nChoices:\n{choice_lines}"
    return problem.question


def build_initial_messages(problem: Problem) -> list[dict[str, str]]:
    """Build chat messages for Step 0 (initial solving pass)."""
    problem_text = format_problem_text(problem)

    if problem.dataset == "gsm8k":
        system_prompt = (
            "You are a careful math problem solver. Solve the problem step by step, "
            "showing your arithmetic clearly. End your response with your final numerical "
            "answer inside \\boxed{...} (for example, \\boxed{42})."
        )
        user_prompt = (
            f"Solve the following math word problem step by step. "
            f"Put only the final numerical answer inside \\boxed{{}}.\n\n"
            f"Problem:\n{problem_text}"
        )
    elif problem.dataset == "arc_challenge":
        system_prompt = (
            "You are a careful science and reasoning expert. Analyze the question and "
            "evaluate the choices step by step. End your response with ONLY the single "
            "best choice letter inside \\boxed{...} (for example, \\boxed{B})."
        )
        user_prompt = (
            f"Answer the following multiple-choice question step by step. "
            f"Put only the single capital choice letter inside \\boxed{{}}.\n\n"
            f"Question:\n{problem_text}"
        )
    else:
        raise ValueError(f"Unknown dataset: {problem.dataset}")

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_refinement_messages(
    problem: Problem,
    prev_response: str,
    step: int,
) -> list[dict[str, str]]:
    """Build chat messages for Steps 1..T_max-1 (self-critique & revision pass)."""
    problem_text = format_problem_text(problem)

    if problem.dataset == "gsm8k":
        system_prompt = (
            "You are a meticulous mathematical verifier and problem solver. "
            "Critically audit the previous solution from scratch without assuming it is correct. "
            "End your response with the final numerical answer inside \\boxed{...}."
        )
        user_prompt = (
            f"Original Problem:\n{problem_text}\n\n"
            f"Previous Solution (Attempt {step}):\n{prev_response}\n\n"
            f"Review Instructions:\n"
            f"1. Re-check every reasoning step, unit conversion, and arithmetic calculation independently.\n"
            f"2. Explicitly state whether you found an error in the previous solution. "
            f"If there is an error, explain what went wrong and compute the corrected solution.\n"
            f"3. If every step is verified correct, briefly confirm the reasoning.\n"
            f"4. Conclude with your final numerical answer inside \\boxed{{}}."
        )
    elif problem.dataset == "arc_challenge":
        system_prompt = (
            "You are a meticulous scientific reviewer. Always write a thorough step-by-step "
            "verification of the previous reasoning and the alternative choices before giving "
            "your final answer. Never output only a boxed letter without explanation. "
            "At the very end of your response, state the final choice letter inside \\boxed{...}."
        )
        user_prompt = (
            f"Original Question:\n{problem_text}\n\n"
            f"Previous Reasoning (Attempt {step}):\n{prev_response}\n\n"
            f"Review Instructions:\n"
            f"1. Re-read the question carefully and audit every scientific claim in the previous reasoning.\n"
            f"2. Explicitly evaluate each of the other choices to check whether another option is more accurate.\n"
            f"3. State clearly whether you found an error or misinterpretation. "
            f"If you found an error, explain why and select the corrected choice; otherwise confirm the choice.\n"
            f"4. After your written verification, conclude on the last line with: Final Answer: \\boxed{{LETTER}}"
        )
    else:
        raise ValueError(f"Unknown dataset: {problem.dataset}")

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

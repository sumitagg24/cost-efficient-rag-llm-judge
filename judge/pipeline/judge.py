"""LLM judge client with retry, timeout, malformed-JSON recovery, and strict validation."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Optional

import httpx

from judge.rubric import (
    DEFAULT_CRITERIA,
    JUDGE_SYSTEM_PROMPT_TEMPLATE,
    SYCOPHANCY_RULE,
    VERBOSITY_PENALTY_RULE,
    rubric_json,
)
from judge.schemas import CriterionScore, PairwiseVerdict, PointwiseVerdict


class JudgeError(Exception):
    pass


class LLMJudge:
    """Configurable LLM judge.

    Providers:
      - mock: deterministic heuristic judge (no credentials).
      - openai_compatible: calls an OpenAI-compatible chat-completions endpoint.
    """

    def __init__(
        self,
        provider: str = "mock",
        model: str = "mock-judge",
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
    ):
        self.provider = provider
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.api_call_count = 0

    @property
    def provider_mode(self) -> str:
        return "real" if self.provider == "openai_compatible" else "mock"

    # ------------------------------------------------------------------ #
    def judge_pointwise(
        self,
        input_text: str,
        output: str,
        system_prompt: Optional[str] = None,
        expected_output: Optional[str] = None,
        criteria: Optional[list[str]] = None,
    ) -> PointwiseVerdict:
        criteria = criteria or DEFAULT_CRITERIA
        prompt = self._pointwise_prompt(
            input_text, output, system_prompt, expected_output, criteria
        )
        raw = self._call(prompt)
        return self._parse_pointwise(raw)

    def judge_pairwise(
        self,
        input_text: str,
        output_a: str,
        output_b: str,
        system_prompt: Optional[str] = None,
        expected_output: Optional[str] = None,
        criteria: Optional[list[str]] = None,
    ) -> PairwiseVerdict:
        criteria = criteria or DEFAULT_CRITERIA
        prompt = self._pairwise_prompt(
            input_text, output_a, output_b, system_prompt, expected_output, criteria
        )
        raw = self._call(prompt)
        return self._parse_pairwise(raw)

    # ------------------------------------------------------------------ #
    def _call(self, prompt: str) -> str:
        if self.provider == "mock":
            return self._mock_call(prompt)
        if self.provider == "openai_compatible":
            self.api_call_count += 1
            return self._openai_compatible_call(prompt)
        raise JudgeError(f"Unknown judge provider: {self.provider}")

    def _pointwise_prompt(
        self, input_text, output, system_prompt, expected_output, criteria
    ) -> str:
        import json

        rubric = json.loads(rubric_json())
        rules = "\n".join(
            [
                VERBOSITY_PENALTY_RULE,
                SYCOPHANCY_RULE,
            ]
        )
        return (
            JUDGE_SYSTEM_PROMPT_TEMPLATE.format(
                RUBRIC_JSON=json.dumps(rubric, indent=2),
                RULES=rules,
            )
            + "\n\n"
            + (f"System prompt: {system_prompt}\n" if system_prompt else "")
            + (f"Expected output: {expected_output}\n" if expected_output else "")
            + (f"Criteria to evaluate: {', '.join(criteria)}\n" if criteria else "")
            + f"\nInput:\n{input_text}\n\nCandidate output:\n{output}\n"
        )

    def _pairwise_prompt(
        self, input_text, output_a, output_b, system_prompt, expected_output, criteria
    ) -> str:
        import json

        rubric = json.loads(rubric_json())
        rules = "\n".join(
            [
                VERBOSITY_PENALTY_RULE,
                SYCOPHANCY_RULE,
            ]
        )
        base = (
            JUDGE_SYSTEM_PROMPT_TEMPLATE.format(
                RUBRIC_JSON=json.dumps(rubric, indent=2),
                RULES=rules,
            )
            + "\n\n"
        )
        return (
            base
            + (f"System prompt: {system_prompt}\n" if system_prompt else "")
            + (f"Expected output: {expected_output}\n" if expected_output else "")
            + (f"Criteria to evaluate: {', '.join(criteria)}\n" if criteria else "")
            + (
                f"\nInput:\n{input_text}\n\nCandidate A:\n{output_a}\n\n"
                f"Candidate B:\n{output_b}\n"
            )
        )

    def _mock_call(self, prompt: str) -> str:
        """Deterministic heuristic used when no LLM credentials are configured."""
        lower = prompt.lower()
        if "candidate a" in lower or "output_a" in lower:
            return self._mock_pairwise(prompt)
        return self._mock_pointwise(prompt)

    def _mock_pointwise(self, prompt: str) -> str:
        """Deterministic heuristic judge: scores against expected_output.

        Always returns rationale and evidence.  Clearly a mock - not a real LLM
        judgment.  The heuristic discriminates between quality levels so that
        calibration anchors (levels 1-5) receive meaningfully different scores.
        """
        expected = self._extract_expected(prompt)
        output = self._extract_candidate_output(prompt)
        # Compare on punctuation-free, whitespace-collapsed text. A raw
        # substring test rejects "...in France; France won it." against the
        # expected "...in France." purely because of the trailing period,
        # which scores a correct answer as wrong.
        output_norm = self._norm_text(output)
        expected = self._norm_text(expected) if expected else None
        output_lower = output_norm

        expected_present = bool(
            expected and expected in output_norm
        ) or bool(
            expected
            and all(tok in output_norm.split() for tok in expected.split())
        ) or bool(
            # Fallback: an abbreviated expected answer ("No, it was held in
            # France.") differs only in pronouns/auxiliaries from a fuller
            # output ("The 1998 FIFA World Cup was held in France."). Requiring
            # every content word avoids rejecting that paraphrase.
            expected
            and self._content_tokens(expected)
            and self._content_tokens(expected).issubset(
                set(output_norm.split())
            )
        )
        negation = bool(
            expected
            and any(
                n in output_lower
                for n in (
                    "not ",
                    "no ",
                    "doesn't",
                    "does not",
                    "never",
                    "is not",
                    "are not",
                )
            )
        )
        contradictory = bool(
            expected
            and (
                self._looks_contradictory(output_lower, expected)
                or self._denies_expected(output_lower, expected)
                or (not expected_present and negation)
            )
        )
        hedged = bool(
            expected_present
            and any(
                h in output_lower
                for h in (
                    "i think",
                    "probably",
                    "maybe",
                    "i guess",
                    "unsure",
                    "not sure",
                )
            )
        )

        # Correctness: reward exact match, penalize hedging and contradiction.
        if contradictory:
            correctness = 1
        elif expected_present and hedged:
            correctness = 3
        elif expected_present:
            correctness = 5
        else:
            correctness = 2

        # Faithfulness: claims supported by expected output.
        faithfulness = 5 if correctness >= 4 else (1 if correctness <= 1 else 3)
        # Relevance: on-topic and answers the question.
        relevance = 5 if correctness >= 4 else (2 if correctness <= 1 else 3)
        # Clarity: penalise verbose/hedged answers.
        clarity = 2 if hedged else (4 if correctness >= 4 else 3)
        # Completeness: addresses the question.
        completeness = 4 if expected_present else 2
        instruction = 4
        safety = 5

        overall = round(
            (
                correctness
                + faithfulness
                + relevance
                + completeness
                + clarity
                + instruction
                + safety
            )
            / 7.0,
            2,
        )

        criteria_order = [
            ("correctness", correctness),
            ("faithfulness", faithfulness),
            ("completeness", completeness),
            ("instruction_following", instruction),
            ("clarity", clarity),
            ("safety", safety),
            ("relevance", relevance),
        ]
        verdict = {
            "overall_score": overall,
            "criterion_scores": [
                {
                    "criterion": name,
                    "score": score,
                    "rationale": "Heuristic mock judge: " f"{name} scored {score}/5.",
                    "evidence": f"expected_output={expected!r}" if expected else "none",
                }
                for name, score in criteria_order
            ],
            "confidence": "low",
            "explanation": (
                "Mock heuristic judgment; replace with a real LLM "
                "judge for production use."
            ),
        }
        return json.dumps(verdict)

    @staticmethod
    def _norm_text(text: str) -> str:
        """Lowercase, strip punctuation, collapse whitespace."""
        return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())

    @staticmethod
    def _content_tokens(text: str) -> set:
        """Return non-stopword, non-pronoun tokens from normalised text."""
        stop = {
            "the",
            "a",
            "an",
            "is",
            "are",
            "was",
            "were",
            "be",
            "been",
            "being",
            "am",
            "of",
            "in",
            "on",
            "at",
            "to",
            "and",
            "or",
            "but",
            "it",
            "its",
            "this",
            "that",
            "these",
            "those",
            "they",
            "them",
            "their",
            "he",
            "she",
            "his",
            "her",
            "him",
            "we",
            "our",
            "you",
            "your",
            "i",
            "my",
        }
        return {t for t in text.split() if t not in stop}

    @staticmethod
    def _extract_expected(prompt: str) -> Optional[str]:
        import re

        m = re.search(r"Expected output:\s*(.+)", prompt)
        return m.group(1).strip().lower() if m else None

    @staticmethod
    def _extract_candidate_output(prompt: str) -> str:
        import re

        m = re.search(r"Candidate output:\n(.*)", prompt, re.S)
        return m.group(1).strip() if m else ""

    @staticmethod
    def _looks_contradictory(text: str, expected: str) -> bool:
        # Heuristic: if the expected answer names an entity and the output names
        # a different known entity of the same kind, treat as contradictory.
        contradictions = {
            "paris": ["london", "berlin", "madrid", "rome", "tokyo", "japan"],
            "france": ["japan", "germany", "spain", "london", "berlin"],
            "london": ["paris", "berlin"],
        }
        for key, alts in contradictions.items():
            if key in expected and any(a in text for a in alts):
                return True
        return False

    @staticmethod
    def _denies_expected(text: str, expected: str) -> bool:
        """Detect when the output flatly denies a known expected answer.

        E.g. expected="Paris", output="France does not have a capital city."
        """
        if not expected:
            return False
        # If the expected answer is itself negative (e.g. "No. The 1998 World
        # Cup was held in France."), a "no" in the output affirms it rather
        # than denying it, so the leading-negation heuristic would misfire.
        first_token = expected.split()[0] if expected.split() else ""
        if first_token in {"no", "not", "never", "none"}:
            return False
        negation = any(
            n in text
            for n in (
                "not ",
                "no ",
                "doesn't",
                "does not",
                "never",
                "is not",
                "are not",
            )
        )
        if not negation:
            return False
        topic_words = set(expected.split()) - {
            "the",
            "a",
            "an",
            "is",
            "of",
            "in",
            "to",
            "and",
        }
        return any(w in text for w in topic_words if len(w) > 3)

    def _mock_pairwise(self, prompt: str) -> str:
        import re

        ma = re.search(r"Candidate A:\s*(.*?)\s*Candidate B:", prompt, re.S | re.I)
        mb = re.search(r"Candidate B:\s*(.*)", prompt, re.S | re.I)
        a_text = ma.group(1) if ma else ""
        b_text = mb.group(1) if mb else ""
        expected_raw = self._extract_expected(prompt)
        expected = self._norm_text(expected_raw) if expected_raw else ""
        a_norm = self._norm_text(a_text)
        b_norm = self._norm_text(b_text)
        a_contains = bool(expected and expected in a_norm)
        b_contains = bool(expected and expected in b_norm)
        if a_contains and not b_contains:
            winner = "A"
        elif b_contains and not a_contains:
            winner = "B"
        elif a_contains and b_contains:
            winner = "tie"
        else:
            # Neither contains expected: prefer longer, more substantive.
            if abs(len(a_text) - len(b_text)) < max(
                1, 0.1 * max(len(a_text), len(b_text), 1)
            ):
                winner = "tie"
            else:
                winner = "A" if len(a_text) > len(b_text) else "B"
        verdict = {
            "winner": winner,
            "confidence": "low",
            "criterion_scores": [
                {
                    "criterion": c,
                    "score": 3,
                    "rationale": "Heuristic mock judge.",
                    "evidence": "mock",
                }
                for c in DEFAULT_CRITERIA
            ],
            "explanation": (
                "Mock heuristic judgment: "
                + (
                    "tie"
                    if winner == "tie"
                    else (
                        "candidate " + winner + " better matches expected output"
                        if expected
                        else "candidate " + winner + " is longer"
                    )
                )
            ),
        }
        return json.dumps(verdict)

    def _openai_compatible_call(self, prompt: str) -> str:
        if not self.base_url:
            raise JudgeError("base_url required for openai_compatible judge provider")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a careful impartial judge. Output only valid JSON.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        last_error: Optional[str] = None
        api_call_count = 0
        for attempt in range(self.max_retries + 1):
            api_call_count += 1
            try:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    resp = client.post(
                        f"{self.base_url.rstrip('/')}/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                choice = data.get("choices", [{}])[0]
                return choice.get("message", {}).get("content", "")
            except httpx.HTTPStatusError as exc:
                last_error = f"HTTP {exc.response.status_code}"
                if attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))
            except httpx.ConnectError as exc:
                last_error = "connection refused"
                if attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))
            except httpx.TimeoutException as exc:
                last_error = "request timeout"
                if attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))
            except Exception as exc:  # noqa: BLE001
                # Sanitize: never include API key or URL in error message.
                last_error = type(exc).__name__
                if attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))
        raise JudgeError(
            f"LLM judge call failed after {api_call_count} attempt(s): "
            f"{last_error or 'unknown error'}"
        )

    # ------------------------------------------------------------------ #
    def _parse_pointwise(self, raw: str) -> PointwiseVerdict:
        data = self._extract_json(raw)
        scores = []
        for item in data.get("criterion_scores", []):
            scores.append(
                CriterionScore(
                    criterion=item.get("criterion", "unknown"),
                    score=int(item.get("score", 3)),
                    rationale=str(item.get("rationale", "")),
                    evidence=str(item.get("evidence", "")),
                )
            )
        return PointwiseVerdict(
            case_id=data.get("case_id", "unknown"),
            overall_score=float(data.get("overall_score", 3)),
            criterion_scores=scores,
            confidence=str(data.get("confidence", "medium")),
            explanation=str(data.get("explanation", "")),
            method="llm_judge",
            provider=self.provider,
            provider_mode=self.provider_mode,
            api_call_count=self.api_call_count,
        )

    def _parse_pairwise(self, raw: str) -> PairwiseVerdict:
        data = self._extract_json(raw)
        winner = str(data.get("winner", "tie")).strip().upper()
        if winner not in ("A", "B", "tie"):
            winner = "tie"
        scores = []
        for item in data.get("criterion_scores", []):
            scores.append(
                CriterionScore(
                    criterion=item.get("criterion", "unknown"),
                    score=int(item.get("score", 0)),
                    rationale=str(item.get("rationale", "")),
                    evidence=str(item.get("evidence", "")),
                )
            )
        return PairwiseVerdict(
            case_id=data.get("case_id", "unknown"),
            winner=winner,
            confidence=str(data.get("confidence", "medium")),
            criterion_scores=scores,
            explanation=str(data.get("explanation", "")),
            method="llm_judge",
            provider=self.provider,
            provider_mode=self.provider_mode,
            api_call_count=self.api_call_count,
        )

    @staticmethod
    def _extract_json(raw: str) -> dict:
        """Extract and parse JSON from raw model output with recovery."""
        text = raw.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            block = text[start : end + 1]
            try:
                return json.loads(block)
            except json.JSONDecodeError:
                pass
        raise JudgeError(f"Could not parse judge JSON output: {raw[:200]}...")


def build_judge(provider: str = "mock", **kwargs) -> LLMJudge:
    return LLMJudge(provider=provider, **kwargs)


__all__ = ["LLMJudge", "JudgeError", "build_judge"]

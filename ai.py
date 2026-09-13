"""
Standalone rule-based AI engine for Sudarshan.

This file is intentionally not integrated into the app yet.
It provides deterministic utilities for:
- raw question parsing
- question validation
- topic inference
- test payload creation
- attempt analysis
- weak-topic insights
- retry test generation
- simple next-step recommendations
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import re
from typing import Any

from parser import parse_questions


OPTION_ORDER = ["A", "B", "C", "D"]
OPTION_RE = re.compile(r"^\(?([A-D])\)?[.)]?\s*(.+)$", re.IGNORECASE)
ANSWER_RE = re.compile(r"^(?:answer|ans|uttar|उत्तर)\s*[:\uFF1A-]?\s*([A-D])\b", re.IGNORECASE)
SUBJECTIVE_ANSWER_RE = re.compile(r"^(?:answer|ans|uttar|उत्तर)\s*[:\uFF1A-]?\s*(.+)$", re.IGNORECASE)
CHECKMARK_RE = re.compile(r"[\u2714\u2713]|\u00E2\u0153\u201D")


DEFAULT_TOPIC_RULES = {
    "rashtravaad": [
        r"\bm(e|ej)ini\b",
        r"\bbismarck\b",
        r"\bcavour\b",
        r"\bgaribaldi\b",
        r"vienna",
        r"frankfurt",
        r"sedan",
        r"nationalism",
        r"राष्ट्रवाद",
        r"मेजिनी",
        r"बिस्मार्क",
        r"कावूर",
        r"गैरीबाल्डी",
        r"वियना",
        r"फ्रैंकफर्ट",
        r"सेडान",
    ],
    "loktantra": [
        r"democracy",
        r"election",
        r"voting",
        r"लोकतंत्र",
        r"मतदान",
        r"चुनाव",
    ],
    "arthvyavastha": [
        r"economy",
        r"agriculture",
        r"industry",
        r"अर्थव्यवस्था",
        r"कृषि",
        r"उद्योग",
    ],
    "vigyan": [
        r"acid",
        r"base",
        r"reaction",
        r"धातु",
        r"अभिक्रिया",
        r"अम्ल",
        r"क्षार",
    ],
    "ganit": [
        r"equation",
        r"probability",
        r"trigonometry",
        r"समीकरण",
        r"त्रिकोणमिति",
        r"प्रायिकता",
    ],
    "vyakaran": [
        r"noun",
        r"verb",
        r"tense",
        r"संज्ञा",
        r"क्रिया",
        r"काल",
    ],
}


def clean_text(value: Any) -> str:
    text = str(value or "").replace("\ufeff", "").replace("\r", "").strip()
    return re.sub(r"\s+", " ", text)


def normalize_topic(value: str) -> str:
    topic = clean_text(value).lower().replace(" ", "_")
    return topic or "general"


def split_key_points(value: Any) -> list[str]:
    if isinstance(value, list):
        return [clean_text(item) for item in value if clean_text(item)]
    return [line.strip() for line in str(value or "").splitlines() if line.strip()]


@dataclass
class RuleQuestion:
    question: str
    options: list[str] = field(default_factory=list)
    correct: str = ""
    model_answer: str = ""
    topic: str = "general"
    question_type: str = "MCQ"
    marks: str = ""
    rubric: str = ""
    key_points: list[str] = field(default_factory=list)
    explanation: str = ""

    def to_app_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "options": list(self.options),
            "correct": self.correct,
            "model_answer": self.model_answer or self.correct,
            "topic": self.topic,
            "question_type": self.question_type,
            "marks": self.marks,
            "rubric": self.rubric,
            "key_points": list(self.key_points),
            "explanation": self.explanation,
        }


@dataclass
class RuleTest:
    name: str
    chapter_name: str
    subject: str = "General"
    book: str = ""
    test_type: str = "MCQ"
    pyq_year: str = ""
    questions: list[RuleQuestion] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    def to_app_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "chapter_name": self.chapter_name,
            "subject": self.subject,
            "book": self.book,
            "test_type": self.test_type,
            "pyq_year": self.pyq_year,
            "questions": [question.to_app_dict() for question in self.questions],
            "created_at": self.created_at,
        }

    def to_storage_key(self) -> str:
        return f"{clean_text(self.subject) or 'General'} | {clean_text(self.test_type) or 'MCQ'} | {clean_text(self.chapter_name) or 'Untitled Chapter'}"


@dataclass
class ParseIssue:
    severity: str
    message: str
    question_index: int | None = None


@dataclass
class AttemptInsight:
    score: int
    total: int
    percent: int
    correct_count: int
    wrong_count: int
    weak_topics: dict[str, int]
    topic_stats: dict[str, dict[str, int]]
    wrong_questions: list[dict[str, Any]]


class RuleBasedAI:
    def __init__(self, topic_rules: dict[str, list[str]] | None = None):
        self.topic_rules = topic_rules or DEFAULT_TOPIC_RULES

    def infer_topic(self, question_text: str, fallback: str = "general") -> str:
        text = clean_text(question_text).lower()
        for topic, patterns in self.topic_rules.items():
            for pattern in patterns:
                if re.search(pattern, text, re.IGNORECASE):
                    return normalize_topic(topic)
        return normalize_topic(fallback)

    def detect_test_type(self, raw_text: str, hint: str = "MCQ") -> str:
        text = clean_text(raw_text)
        if hint:
            normalized_hint = clean_text(hint)
            if normalized_hint in {"MCQ", "PYQ", "Subjective"}:
                return normalized_hint
        if re.search(r"बहुविकल्पीय", text):
            return "MCQ"
        if re.search(r"\([A-D]\)", text):
            return "MCQ"
        if re.search(r"(?:answer|uttar|उत्तर|model answer)\s*[:\uFF1A-]", text, re.IGNORECASE):
            return "Subjective"
        return "MCQ"

    def parse_mcq_text(self, raw_text: str, topic_hint: str = "general", question_type: str = "MCQ") -> list[RuleQuestion]:
        prepared_lines: list[tuple[str, str]] = []
        for raw_line in str(raw_text or "").splitlines():
            clean_line = clean_text(raw_line)
            if clean_line:
                prepared_lines.append((str(raw_line), clean_line))

        questions: list[RuleQuestion] = []
        index = 0
        while index < len(prepared_lines):
            raw_question, question_text = prepared_lines[index]
            if OPTION_RE.match(question_text) or ANSWER_RE.match(question_text):
                index += 1
                continue

            index += 1
            options_map: dict[str, str] = {}
            explicit_answer = ""
            marked_answer = ""

            while index < len(prepared_lines) and len(options_map) < 4:
                raw_line, line = prepared_lines[index]
                option_match = OPTION_RE.match(line)
                if not option_match:
                    break
                label = option_match.group(1).upper()
                option_text = clean_text(CHECKMARK_RE.sub("", option_match.group(2)))
                options_map[label] = option_text
                if CHECKMARK_RE.search(raw_line):
                    marked_answer = option_text
                index += 1

            if index < len(prepared_lines):
                answer_match = ANSWER_RE.match(prepared_lines[index][1])
                if answer_match:
                    explicit_answer = answer_match.group(1).upper()
                    index += 1

            if any(label not in options_map for label in OPTION_ORDER):
                continue

            options = [options_map[label] for label in OPTION_ORDER]
            if explicit_answer and explicit_answer in options_map:
                correct_answer = options_map[explicit_answer]
            elif marked_answer:
                correct_answer = marked_answer
            else:
                correct_answer = options[0]

            questions.append(
                RuleQuestion(
                    question=question_text,
                    options=options,
                    correct=correct_answer,
                    model_answer=correct_answer,
                    topic=self.infer_topic(question_text, topic_hint),
                    question_type=question_type,
                )
            )

        return questions

    def parse_subjective_text(self, raw_text: str, topic_hint: str = "general") -> list[RuleQuestion]:
        questions: list[RuleQuestion] = []
        question_text = ""
        answer_text = ""

        def flush() -> None:
            nonlocal question_text, answer_text
            if question_text and answer_text:
                questions.append(
                    RuleQuestion(
                        question=clean_text(question_text),
                        options=[],
                        correct=clean_text(answer_text),
                        model_answer=clean_text(answer_text),
                        topic=self.infer_topic(question_text, topic_hint),
                        question_type="Subjective",
                    )
                )
            question_text = ""
            answer_text = ""

        for raw_line in str(raw_text or "").splitlines():
            line = clean_text(raw_line)
            if not line:
                flush()
                continue

            answer_match = SUBJECTIVE_ANSWER_RE.match(line)
            if answer_match:
                answer_text = answer_match.group(1).strip()
                continue

            if question_text and answer_text:
                flush()
            question_text = f"{question_text} {line}".strip() if question_text else line

        flush()
        return questions

    def parse_raw_text(self, raw_text: str, test_type: str = "MCQ", topic_hint: str = "general") -> list[RuleQuestion]:
        detected_type = self.detect_test_type(raw_text, hint=test_type)
        parsed_items = parse_questions(raw_text, test_type=detected_type, topic=topic_hint)
        questions: list[RuleQuestion] = []
        for item in parsed_items:
            if not isinstance(item, dict):
                continue
            questions.append(
                RuleQuestion(
                    question=clean_text(item.get("question", "")),
                    options=[clean_text(option) for option in item.get("options", []) if clean_text(option)],
                    correct=clean_text(item.get("correct", "")),
                    model_answer=clean_text(item.get("model_answer", item.get("correct", ""))),
                    topic=normalize_topic(item.get("topic", topic_hint)),
                    question_type=clean_text(item.get("question_type", detected_type)) or detected_type,
                    marks=clean_text(item.get("marks", "")),
                    rubric=clean_text(item.get("rubric", "")),
                    key_points=split_key_points(item.get("key_points", [])),
                    explanation=clean_text(item.get("explanation", "")),
                )
            )
        return questions

    def validate_questions(self, questions: list[RuleQuestion]) -> list[ParseIssue]:
        issues: list[ParseIssue] = []
        seen_signatures: set[tuple[str, str]] = set()

        for index, question in enumerate(questions, start=1):
            signature = (clean_text(question.question).lower(), normalize_topic(question.topic))
            if signature in seen_signatures:
                issues.append(ParseIssue("warning", "Duplicate question detected.", index))
            else:
                seen_signatures.add(signature)

            if question.question_type != "Subjective":
                if len(question.options) != 4:
                    issues.append(ParseIssue("error", "MCQ/PYQ question must have exactly 4 options.", index))
                if question.correct and question.correct not in question.options:
                    issues.append(ParseIssue("error", "Correct answer is not present inside options.", index))
            else:
                if not question.model_answer:
                    issues.append(ParseIssue("error", "Subjective question is missing model answer.", index))

            if not question.topic or question.topic == "general":
                issues.append(ParseIssue("info", "Topic could not be inferred strongly; using general.", index))

        return issues

    def build_test(
        self,
        subject: str,
        book: str,
        chapter_name: str,
        test_name: str,
        raw_text: str,
        test_type: str = "MCQ",
        pyq_year: str = "",
        topic_hint: str = "general",
    ) -> RuleTest:
        questions = self.parse_raw_text(raw_text, test_type=test_type, topic_hint=topic_hint)
        return RuleTest(
            name=clean_text(test_name) or clean_text(chapter_name) or "Untitled Test",
            chapter_name=clean_text(chapter_name) or clean_text(test_name) or "Untitled Chapter",
            subject=clean_text(subject) or "General",
            book=clean_text(book),
            test_type=clean_text(test_type) or "MCQ",
            pyq_year=clean_text(pyq_year),
            questions=questions,
        )

    def analyze_attempt(self, test: RuleTest, answers: list[str]) -> AttemptInsight:
        score = 0
        correct_count = 0
        weak_topics: dict[str, int] = {}
        topic_stats: dict[str, dict[str, int]] = {}
        wrong_questions: list[dict[str, Any]] = []

        for index, question in enumerate(test.questions):
            topic = normalize_topic(question.topic)
            bucket = topic_stats.setdefault(topic, {"total": 0, "correct": 0, "wrong": 0})
            bucket["total"] += 1
            answer = answers[index] if index < len(answers) else ""

            is_correct = answer == question.correct
            if question.question_type == "Subjective":
                is_correct = answer in {"Poora Aata Hai", "I Know This"}

            if is_correct:
                score += 1
                correct_count += 1
                bucket["correct"] += 1
            else:
                bucket["wrong"] += 1
                weak_topics[topic] = weak_topics.get(topic, 0) + 1
                wrong_questions.append(question.to_app_dict())

        total = len(test.questions)
        return AttemptInsight(
            score=score,
            total=total,
            percent=round((score / total) * 100) if total else 0,
            correct_count=correct_count,
            wrong_count=max(0, total - correct_count),
            weak_topics=weak_topics,
            topic_stats=topic_stats,
            wrong_questions=wrong_questions,
        )

    def generate_retry_test(self, name: str, wrong_questions: list[dict[str, Any]], subject: str = "Revision") -> RuleTest:
        questions = []
        for item in wrong_questions:
            if not isinstance(item, dict):
                continue
            normalized = RuleQuestion(
                question=clean_text(item.get("question", "")),
                options=[clean_text(option) for option in item.get("options", []) if clean_text(option)],
                correct=clean_text(item.get("correct", "")),
                model_answer=clean_text(item.get("model_answer", item.get("correct", ""))),
                topic=normalize_topic(item.get("topic", "general")),
                question_type=clean_text(item.get("question_type", item.get("test_type", "MCQ"))) or "MCQ",
                marks=clean_text(item.get("marks", "")),
                rubric=clean_text(item.get("rubric", "")),
                key_points=split_key_points(item.get("key_points", [])),
            )
            if normalized.question:
                questions.append(normalized)

        return RuleTest(
            name=clean_text(name) or "Retry Test",
            chapter_name=clean_text(name) or "Retry Test",
            subject=clean_text(subject) or "Revision",
            book="Revision Bank",
            test_type="MCQ",
            questions=questions,
        )

    def chapter_topic_mastery(self, progress_items: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, int]]]:
        mastery: dict[str, dict[str, dict[str, int]]] = {}
        for item in progress_items:
            chapter_name = clean_text(item.get("chapter_name", item.get("test_name", "Unknown Chapter"))) or "Unknown Chapter"
            chapter_bucket = mastery.setdefault(chapter_name, {})
            for topic, stats in item.get("topic_stats", {}).items():
                bucket = chapter_bucket.setdefault(topic, {"total": 0, "correct": 0, "wrong": 0, "attempts": 0, "accuracy": 0})
                bucket["total"] += int(stats.get("total", 0) or 0)
                bucket["correct"] += int(stats.get("correct", 0) or 0)
                bucket["wrong"] += int(stats.get("wrong", 0) or 0)
                bucket["attempts"] += 1

        for topics in mastery.values():
            for stats in topics.values():
                stats["accuracy"] = round((stats["correct"] / stats["total"]) * 100) if stats["total"] else 0

        return mastery

    def recommend_next_step(self, progress_items: list[dict[str, Any]]) -> str:
        chapter_mastery = self.chapter_topic_mastery(progress_items)
        weakest: tuple[str, str, int] | None = None

        for chapter_name, topics in chapter_mastery.items():
            for topic, stats in topics.items():
                accuracy = int(stats.get("accuracy", 0) or 0)
                if weakest is None or accuracy < weakest[2]:
                    weakest = (chapter_name, topic, accuracy)

        if weakest:
            chapter_name, topic, accuracy = weakest
            return f"Next step: chapter '{chapter_name}' me topic '{topic}' ko revise karo. Current accuracy {accuracy}% hai."

        return "Next step: ek short practice test do aur weak topic data collect karo."

    def build_import_payload(
        self,
        subject: str,
        book: str,
        chapter_name: str,
        test_name: str,
        raw_text: str,
        test_type: str = "MCQ",
        pyq_year: str = "",
        topic_hint: str = "general",
    ) -> dict[str, Any]:
        rule_test = self.build_test(
            subject=subject,
            book=book,
            chapter_name=chapter_name,
            test_name=test_name,
            raw_text=raw_text,
            test_type=test_type,
            pyq_year=pyq_year,
            topic_hint=topic_hint,
        )
        return {
            "storage_key": rule_test.to_storage_key(),
            "payload": rule_test.to_app_dict(),
            "issues": [issue.__dict__ for issue in self.validate_questions(rule_test.questions)],
        }


__all__ = [
    "AttemptInsight",
    "ParseIssue",
    "RuleBasedAI",
    "RuleQuestion",
    "RuleTest",
]

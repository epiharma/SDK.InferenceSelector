"""Deterministic signals from a small multilingual lexicon."""

import re
from collections.abc import Iterable
from typing import Literal

from pydantic import Field

from ..features import normalize
from ..schemas import (
    ClassificationResult,
    ExecutionContext,
    PositiveCount,
    Schema,
    Score,
    TaskClassification,
    Text,
)
from .base import merge_requirements

Dimension = Literal[
    "logical_complexity",
    "reasoning_depth",
    "ambiguity",
    "context_requirements",
    "architectural_complexity",
    "execution_scope",
    "operational_risk",
    "verification_requirements",
]


class Rule(Schema):
    name: Text
    phrases: tuple[Text, ...] = Field(min_length=1)
    domains: tuple[Text, ...] = ()
    task_types: tuple[Text, ...] = ()
    levels: dict[Dimension, Score] = Field(default_factory=dict)
    estimated_output_tokens: PositiveCount | None = None
    modalities: frozenset[Text] = frozenset()
    tools: frozenset[Text] = frozenset()


class RuleSettings(Schema):
    default_level: Score = 0.19
    default_output_tokens: PositiveCount = 256
    prompt_context_threshold: PositiveCount = 4_000
    context_requirement_level: Score = 0.55


def _rule(
    name: str,
    phrases: str,
    domains: tuple[str, ...],
    task_type: str,
    output: int,
    **levels: float,
) -> Rule:
    return Rule(
        name=name,
        phrases=tuple(phrases.split("|")),
        domains=domains,
        task_types=(task_type,),
        estimated_output_tokens=output,
        levels=levels,  # type: ignore[arg-type]
    )


DEFAULT_RULES = (
    _rule(
        "translation",
        "translate|traduire|traduis|traduce|übersetze|przetłumacz|翻译|翻訳",
        ("language",),
        "translation",
        384,
    ),
    _rule(
        "transformation",
        "format|reformat|convert|sort alphabetically|summarize|summarise|"
        "streść|podsumuj|résume|resume el|zusammenfassen|整理|总结",
        ("language",),
        "transformation",
        384,
    ),
    _rule(
        "code",
        "write a function|implement|write code|generate code|napisz funkcję|"
        "escribe una función|schreibe eine funktion|écris une fonction|编写函数",
        ("software",),
        "code_generation",
        768,
        logical_complexity=0.42,
        execution_scope=0.52,
        verification_requirements=0.46,
        reasoning_depth=0.43,
    ),
    _rule(
        "debugging",
        "debug|fix a bug|traceback|typeerror|napraw błąd|dépanne|depura|behebe den fehler|调试",
        ("software",),
        "debugging",
        640,
        logical_complexity=0.50,
        reasoning_depth=0.54,
        verification_requirements=0.55,
    ),
    _rule(
        "concurrency",
        "race condition|deadlock|distributed concurrency|data race|"
        "wyścig wątków|zakleszczenie|condición de carrera|interblocage|"
        "wettlaufsituation|竞态条件|死锁",
        ("software",),
        "debugging",
        1024,
        logical_complexity=0.92,
        reasoning_depth=0.92,
        ambiguity=0.65,
        architectural_complexity=0.83,
        verification_requirements=0.84,
        execution_scope=0.65,
    ),
    _rule(
        "distribution",
        "distributed system|multi region|cross-region|microservices|"
        "system rozproszony|systemie rozproszonym|sistema distribuido|système distribué|"
        "verteiltes system|分布式系统",
        ("software",),
        "distributed_systems",
        896,
        architectural_complexity=0.82,
        context_requirements=0.56,
        reasoning_depth=0.66,
    ),
    _rule(
        "architecture",
        "design the architecture|architect a|architecture design|"
        "zaprojektuj architekturę|diseña la arquitectura|conçois l’architecture|"
        "entwirf die architektur|设计架构",
        ("software",),
        "design",
        1280,
        architectural_complexity=0.92,
        reasoning_depth=0.82,
        logical_complexity=0.78,
        context_requirements=0.60,
        execution_scope=0.74,
        verification_requirements=0.65,
    ),
    _rule(
        "mathematics",
        "prove that|mathematical proof|derive|udowodnij|demuestra|démontre|beweise|证明",
        ("mathematics",),
        "reasoning",
        768,
        logical_complexity=0.83,
        reasoning_depth=0.91,
        verification_requirements=0.76,
    ),
    _rule(
        "operational-risk",
        "production migration|sensitive data|access control|"
        "bezpieczeństwo|control de acceso|contrôle d’accès|zugriffskontrolle|访问控制",
        ("operations",),
        "review",
        896,
        operational_risk=0.90,
        verification_requirements=0.82,
        logical_complexity=0.67,
        reasoning_depth=0.63,
    ),
    _rule(
        "workflow",
        "multi-step|agentic workflow|coordinate three|wieloetapowy|"
        "varios pasos|plusieurs étapes|mehrstufig|多步骤",
        ("operations",),
        "workflow",
        1152,
        execution_scope=0.91,
        reasoning_depth=0.72,
        logical_complexity=0.68,
        context_requirements=0.63,
        verification_requirements=0.62,
    ),
    Rule(
        name="image-input",
        phrases=(
            "attached image",
            "imagen adjunta",
            "załączonym obrazie",
            "image jointe",
            "angehängte bild",
            "所附图片",
        ),
        modalities=frozenset({"image"}),
    ),
    Rule(
        name="web-tool",
        phrases=(
            "browse the web",
            "search the web",
            "przeszukaj internet",
            "busca en internet",
            "recherche sur le web",
            "搜索网页",
        ),
        tools=frozenset({"web_search"}),
    ),
)


def _phrase_pattern(phrase: str) -> str:
    phrase = normalize(phrase)
    # Word boundaries help Latin-script precision. CJK text commonly has no spaces.
    if any("\u3040" <= char <= "\u9fff" for char in phrase):
        return re.escape(phrase)
    return rf"(?<!\w){re.escape(phrase)}(?!\w)"


class RuleClassifier:
    def __init__(
        self, rules: Iterable[Rule] = DEFAULT_RULES, *, settings: RuleSettings | None = None
    ) -> None:
        self._settings = settings or RuleSettings()
        self._rules = tuple(
            (rule, re.compile("|".join(map(_phrase_pattern, rule.phrases)))) for rule in rules
        )

    def classify(self, prompt: str, context: ExecutionContext) -> ClassificationResult:
        normalized = normalize(prompt)
        settings = self._settings
        domains: set[str] = set()
        types: set[str] = set()
        modalities = {"text"}
        tools: set[str] = set()
        signals: list[str] = []
        output = settings.default_output_tokens
        dimensions = dict.fromkeys(
            (
                "logical_complexity",
                "reasoning_depth",
                "ambiguity",
                "context_requirements",
                "architectural_complexity",
                "execution_scope",
                "verification_requirements",
            ),
            settings.default_level,
        )
        dimensions["operational_risk"] = 0.0
        for rule, pattern in self._rules:
            if not pattern.search(normalized):
                continue
            signals.append(rule.name)
            domains.update(rule.domains)
            types.update(rule.task_types)
            modalities.update(rule.modalities)
            tools.update(rule.tools)
            output = max(output, rule.estimated_output_tokens or 0)
            for name, value in rule.levels.items():
                dimensions[name] = max(dimensions[name], value)
        if max(len(prompt), context.context_tokens * 4) >= settings.prompt_context_threshold:
            dimensions["context_requirements"] = max(
                dimensions["context_requirements"], settings.context_requirement_level
            )
            signals.append("large-context")
        task = TaskClassification.model_validate(
            {
                "domains": sorted(domains or {"general"}),
                "task_types": sorted(types or {"question"}),
                "estimated_output_tokens": output,
                "required_modalities": modalities,
                "required_tools": tools,
                "signals": signals,
                **dimensions,
            }
        )
        return ClassificationResult(task=merge_requirements(task, context), backend="rules")

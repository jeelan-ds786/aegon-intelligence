from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import cast

import pytest
from aegon_api.llm import FakeLlm, GeminiClient, OllamaClient

from evaluations.generation.runner import (
    EvaluationRow,
    aggregate_metrics,
    build_client,
    cohens_kappa,
    compare,
    evaluate,
    main,
    metric_values,
    render_markdown,
    select_rows,
)

DATASET = Path("evaluations/generation/dataset")


def test_metric_values_cover_grounding_and_refusal() -> None:
    metrics = metric_values(
        claim_verdicts=(True, False),
        cited_ids=("gold", "wrong"),
        context_ids=("gold", "wrong"),
        gold_ids=frozenset({"gold"}),
        answerable=True,
        refused=False,
        relevance=0.75,
    )

    assert metrics == {
        "faithfulness": 0.5,
        "answer_relevance": 0.75,
        "context_precision": 0.5,
        "context_recall": 1.0,
        "citation_precision": 0.5,
        "citation_recall": 1.0,
        "answerability_accuracy": 1.0,
        "false_refusal": 0.0,
    }


def test_correct_refusal_has_complete_empty_set_metrics() -> None:
    metrics = metric_values(
        claim_verdicts=(),
        cited_ids=(),
        context_ids=(),
        gold_ids=frozenset(),
        answerable=False,
        refused=True,
        relevance=1.0,
    )

    assert metrics["faithfulness"] == 1.0
    assert metrics["context_precision"] == 1.0
    assert metrics["context_recall"] == 1.0
    assert metrics["citation_precision"] == 1.0
    assert metrics["citation_recall"] == 1.0
    assert metrics["answerability_accuracy"] == 1.0


def test_kappa_accounts_for_chance_agreement() -> None:
    assert cohens_kappa((True, True, False, False), (True, True, False, False)) == 1.0
    assert cohens_kappa((True, True, False, False), (True, False, True, False)) == 0.0

    with pytest.raises(ValueError, match="equally sized"):
        cohens_kappa((), ())


def test_limited_profile_is_stratified() -> None:
    rows = [
        EvaluationRow(str(index), "question", frozenset(), answerable, "claim", supported)
        for index, (supported, answerable) in enumerate(
            ((True, True), (True, True), (False, True), (False, True), (False, False))
        )
    ]

    selected = select_rows(rows, 3)

    assert [(row.human_supported, row.answerable) for row in selected] == [
        (True, True),
        (False, True),
        (False, False),
    ]


def test_false_refusal_rate_uses_only_answerable_samples() -> None:
    rows = [
        EvaluationRow(str(index), "question", frozenset(), answerable, "claim", False)
        for index, answerable in enumerate((True, True, False, False))
    ]

    metrics = aggregate_metrics({"faithfulness": 4.0, "false_refusal": 1.0}, rows)

    assert metrics == {"faithfulness": 1.0, "false_refusal_rate": 0.5}


def test_comparator_enforces_quality_gates() -> None:
    metrics = {
        "faithfulness": 1.0,
        "answer_relevance": 1.0,
        "context_precision": 1.0,
        "context_recall": 1.0,
        "citation_precision": 1.0,
        "citation_recall": 1.0,
        "answerability_accuracy": 1.0,
        "false_refusal_rate": 0.0,
    }
    baseline = {"metrics": metrics}
    regressed = {"metrics": {**metrics, "faithfulness": 0.90}}

    assert compare(baseline, baseline) == []
    assert compare(regressed, baseline) == [
        "faithfulness regressed by more than 0.02",
        "faithfulness is below 0.92",
    ]


def test_fake_profile_runs_end_to_end() -> None:
    report = asyncio.run(evaluate(DATASET, "ci", 6))
    metrics = cast(dict[str, float], report["metrics"])

    assert report["sample_count"] == 6
    assert metrics["faithfulness"] == 1.0
    assert metrics["citation_precision"] == 1.0
    assert metrics["false_refusal_rate"] == 0.0
    assert "Cohen's kappa: 1.0000" in render_markdown(report)


def test_provider_configuration_is_explicit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake, fake_model, _ = build_client("ci")
    assert isinstance(fake, FakeLlm)
    assert fake_model == "fake-llm"

    monkeypatch.delenv("AEGON_OLLAMA_MODEL", raising=False)
    with pytest.raises(ValueError, match="AEGON_OLLAMA_MODEL"):
        build_client("local")
    monkeypatch.setenv("AEGON_OLLAMA_MODEL", "qwen3:8b")
    local, local_model, local_version = build_client("local")
    assert isinstance(local, OllamaClient)
    assert (local_model, local_version) == ("qwen3:8b", "unrecorded")

    for name in ("GEMINI_PROJECT", "GEMINI_LOCATION", "GEMINI_MODEL", "GEMINI_ACCESS_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match="scheduled profile requires"):
        build_client("scheduled")
    monkeypatch.setenv("GEMINI_PROJECT", "test-project")
    monkeypatch.setenv("GEMINI_LOCATION", "us-central1")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test")
    monkeypatch.setenv("GEMINI_ACCESS_TOKEN", "ephemeral-test-token")
    scheduled, scheduled_model, scheduled_version = build_client("scheduled")
    assert isinstance(scheduled, GeminiClient)
    assert (scheduled_model, scheduled_version) == ("gemini-test", "configured")


def test_report_is_json_serializable() -> None:
    report = asyncio.run(evaluate(DATASET, "ci", 3))

    assert json.loads(json.dumps(report))["profile"] == "ci"


def test_cli_writes_json_and_markdown(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generation-evaluation",
            "--dataset",
            str(DATASET),
            "--output-dir",
            str(tmp_path),
            "--profile",
            "ci",
            "--limit",
            "3",
        ],
    )

    assert main() == 0
    assert (tmp_path / "generation-ci.json").is_file()
    assert (tmp_path / "generation-ci.md").is_file()

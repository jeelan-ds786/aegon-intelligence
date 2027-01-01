"""Provider-neutral generation evaluation, calibration, and regression CLI."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from aegon_api.generation import (
    ClaimForVerification,
    GeneratedAnswer,
    VerificationResult,
    generation_request,
    verification_request,
)
from aegon_api.llm import FakeLlm, GeminiClient, LlmClient, LlmRequest, OllamaClient
from pydantic import SecretStr

Profile = Literal["ci", "local", "scheduled"]


@dataclass(frozen=True, slots=True)
class CorpusChunk:
    chunk_id: str
    text: str


@dataclass(frozen=True, slots=True)
class EvaluationRow:
    row_id: str
    question: str
    gold_chunk_ids: frozenset[str]
    answerable: bool
    calibration_claim: str
    human_supported: bool


@dataclass(frozen=True, slots=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cost_microusd: int = 0

    def add(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cost_microusd + other.cost_microusd,
        )


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8") as handle:
        return [cast(dict[str, object], json.loads(line)) for line in handle if line.strip()]


def load_dataset(directory: Path) -> tuple[list[CorpusChunk], list[EvaluationRow], str]:
    manifest_path = directory / "MANIFEST.json"
    manifest = cast(dict[str, object], json.loads(manifest_path.read_text(encoding="utf-8")))
    corpus_path = directory / str(manifest["corpus_path"])
    rows_path = directory / str(manifest["questions_path"])
    labels_path = directory / "labels.json"
    paths = {
        "corpus": corpus_path,
        "questions": rows_path,
        "labels": labels_path,
    }
    for filename, path in paths.items():
        expected = str(cast(Mapping[str, object], manifest["sha256"])[filename])
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{filename} checksum does not match MANIFEST.json")

    label_data = cast(dict[str, object], json.loads(labels_path.read_text(encoding="utf-8")))
    supported_ids = {str(value) for value in cast(Sequence[object], label_data["supported_ids"])}

    chunks = [
        CorpusChunk(chunk_id=str(item["chunk_id"]), text=str(item["text"]))
        for item in _read_jsonl(corpus_path)
    ]
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    rows: list[EvaluationRow] = []
    for item in _read_jsonl(rows_path):
        row_id = str(item["id"])
        gold_ids = frozenset(str(value) for value in cast(Sequence[object], item["gold_chunk_ids"]))
        supported = row_id in supported_ids
        calibration_claim = "Python guarantees this unsupported calibration claim."
        if supported and gold_ids:
            calibration_claim = by_id[sorted(gold_ids)[0]].text
        rows.append(
            EvaluationRow(
                row_id=row_id,
                question=str(item["query"]),
                gold_chunk_ids=gold_ids,
                answerable=bool(item["answerable"]),
                calibration_claim=calibration_claim,
                human_supported=supported,
            )
        )
    if len(rows) != 100:
        raise ValueError("generation calibration dataset must contain exactly 100 samples")
    if {row.human_supported for row in rows} != {False, True}:
        raise ValueError("calibration labels must contain both classes")
    row_ids = {row.row_id for row in rows}
    if not supported_ids <= row_ids:
        raise ValueError("calibration labels contain unknown evaluation rows")
    chunk_ids = set(by_id)
    if any(not row.gold_chunk_ids <= chunk_ids for row in rows):
        raise ValueError("every gold chunk must exist in the corpus")
    return chunks, rows, hashlib.sha256(manifest_path.read_bytes()).hexdigest()


def build_client(profile: Profile) -> tuple[LlmClient, str, str]:
    if profile == "ci":
        return FakeLlm(), "fake-llm", "deterministic-v1"
    if profile == "local":
        model = os.environ.get("AEGON_OLLAMA_MODEL")
        if not model:
            raise ValueError("AEGON_OLLAMA_MODEL is required for the local profile")
        return (
            OllamaClient(
                model=model,
                base_url=os.environ.get("AEGON_OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
            ),
            model,
            os.environ.get("AEGON_OLLAMA_MODEL_DIGEST", "unrecorded"),
        )
    required = ("GEMINI_PROJECT", "GEMINI_LOCATION", "GEMINI_MODEL", "GEMINI_ACCESS_TOKEN")
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise ValueError(f"scheduled profile requires: {', '.join(missing)}")
    model = os.environ["GEMINI_MODEL"]
    return (
        GeminiClient(
            project_id=os.environ["GEMINI_PROJECT"],
            location=os.environ["GEMINI_LOCATION"],
            model=model,
            access_token=SecretStr(os.environ["GEMINI_ACCESS_TOKEN"]),
            input_microusd_per_million_tokens=int(os.environ.get("GEMINI_INPUT_MICROUSD", "0")),
            output_microusd_per_million_tokens=int(os.environ.get("GEMINI_OUTPUT_MICROUSD", "0")),
        ),
        model,
        os.environ.get("GEMINI_MODEL_VERSION", "configured"),
    )


def cohens_kappa(human: Sequence[bool], judge: Sequence[bool]) -> float:
    if len(human) != len(judge) or not human:
        raise ValueError("kappa requires equally sized, non-empty labels")
    observed = sum(left == right for left, right in zip(human, judge, strict=True)) / len(human)
    human_yes = sum(human) / len(human)
    judge_yes = sum(judge) / len(judge)
    expected = human_yes * judge_yes + (1 - human_yes) * (1 - judge_yes)
    return 1.0 if expected == 1.0 and observed == 1.0 else (observed - expected) / (1 - expected)


def metric_values(
    *,
    claim_verdicts: Sequence[bool],
    cited_ids: Sequence[str],
    context_ids: Sequence[str],
    gold_ids: frozenset[str],
    answerable: bool,
    refused: bool,
    relevance: float,
) -> dict[str, float]:
    cited = set(cited_ids)
    context = set(context_ids)
    supported = sum(claim_verdicts) / len(claim_verdicts) if claim_verdicts else float(refused)
    context_precision = len(context & gold_ids) / len(context) if context else float(not gold_ids)
    context_recall = len(context & gold_ids) / len(gold_ids) if gold_ids else float(not context)
    citation_precision = len(cited & gold_ids) / len(cited) if cited else float(not gold_ids)
    citation_recall = len(cited & gold_ids) / len(gold_ids) if gold_ids else float(not cited)
    return {
        "faithfulness": supported,
        "answer_relevance": relevance,
        "context_precision": context_precision,
        "context_recall": context_recall,
        "citation_precision": citation_precision,
        "citation_recall": citation_recall,
        "answerability_accuracy": float(refused != answerable),
        "false_refusal": float(answerable and refused),
    }


def _token_relevance(question: str, answer: str) -> float:
    stop = {"a", "about", "and", "does", "for", "how", "is", "the", "what", "which"}

    def tokens(value: str) -> set[str]:
        return {token.strip(".,?!:;()\"'").casefold() for token in value.split()} - stop

    question_tokens = tokens(question)
    return len(question_tokens & tokens(answer)) / max(len(question_tokens), 1)


def select_rows(rows: Sequence[EvaluationRow], limit: int | None) -> list[EvaluationRow]:
    if limit is None or limit >= len(rows):
        return list(rows)
    if limit < 3:
        raise ValueError("limited profiles require at least three stratified samples")
    groups = (
        [row for row in rows if row.human_supported],
        [row for row in rows if not row.human_supported and row.answerable],
        [row for row in rows if not row.answerable],
    )
    selected: list[EvaluationRow] = []
    offsets = [0, 0, 0]
    while len(selected) < limit:
        for index, group in enumerate(groups):
            if len(selected) == limit:
                break
            if offsets[index] < len(group):
                selected.append(group[offsets[index]])
                offsets[index] += 1
    return selected


def aggregate_metrics(
    totals: Mapping[str, float],
    rows: Sequence[EvaluationRow],
) -> dict[str, float]:
    answerable_count = sum(row.answerable for row in rows)
    if not rows or answerable_count == 0:
        raise ValueError("generation metrics require at least one answerable sample")
    metrics = {name: value / len(rows) for name, value in totals.items() if name != "false_refusal"}
    metrics["false_refusal_rate"] = totals.get("false_refusal", 0.0) / answerable_count
    return metrics


async def _complete(client: LlmClient, request: LlmRequest) -> tuple[str, Usage]:
    response = await client.complete(request)
    return response.content, Usage(
        response.usage.input_tokens,
        response.usage.output_tokens,
        response.usage.cost_microusd,
    )


async def evaluate(
    directory: Path,
    profile: Profile,
    limit: int | None,
) -> dict[str, object]:
    chunks, all_rows, dataset_hash = load_dataset(directory)
    rows = select_rows(all_rows, limit)
    client, model, model_version = build_client(profile)
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    totals: dict[str, float] = {}
    usage = Usage()
    judge_labels: list[bool] = []
    latencies: list[float] = []

    for index, row in enumerate(rows):
        started = time.perf_counter()
        gold = [(chunk_id, by_id[chunk_id].text) for chunk_id in sorted(row.gold_chunk_ids)]
        distractor = chunks[(index + 1) % len(chunks)]
        context = gold
        if row.answerable and distractor.chunk_id not in row.gold_chunk_ids:
            context = [*gold, (distractor.chunk_id, distractor.text)]
        generated_raw, generated_usage = await _complete(
            client,
            generation_request(row.question, tuple(context), max_output_tokens=512)[0],
        )
        usage = usage.add(generated_usage)
        generated = GeneratedAnswer.model_validate_json(generated_raw)
        claims = tuple(
            ClaimForVerification(
                claim_id=f"claim-{claim_index}",
                text=sentence.text,
                chunk_ids=sentence.chunk_ids,
            )
            for claim_index, sentence in enumerate(generated.answer_sentences, 1)
        )
        verdicts: tuple[bool, ...] = ()
        if claims:
            verified_raw, verified_usage = await _complete(
                client,
                verification_request(claims, tuple(context), max_output_tokens=512)[0],
            )
            usage = usage.add(verified_usage)
            verified = VerificationResult.model_validate_json(verified_raw)
            verdicts = tuple(verdict.supported for verdict in verified.claims)
        answer = " ".join(sentence.text for sentence in generated.answer_sentences)
        values = metric_values(
            claim_verdicts=verdicts,
            cited_ids=[
                chunk_id
                for sentence in generated.answer_sentences
                for chunk_id in sentence.chunk_ids
            ],
            context_ids=[chunk_id for chunk_id, _ in context],
            gold_ids=row.gold_chunk_ids,
            answerable=row.answerable,
            refused=not generated.answer_sentences,
            relevance=(
                _token_relevance(row.question, answer)
                if row.answerable
                else float(not generated.answer_sentences)
            ),
        )
        for name, value in values.items():
            totals[name] = totals.get(name, 0.0) + value

        calibration_evidence = gold or [(chunks[0].chunk_id, chunks[0].text)]
        calibration_claim = ClaimForVerification(
            claim_id="calibration-claim",
            text=row.calibration_claim,
            chunk_ids=tuple(chunk_id for chunk_id, _ in calibration_evidence),
        )
        calibration_raw, calibration_usage = await _complete(
            client,
            verification_request(
                (calibration_claim,), tuple(calibration_evidence), max_output_tokens=256
            )[0],
        )
        usage = usage.add(calibration_usage)
        calibration = VerificationResult.model_validate_json(calibration_raw)
        judge_labels.append(bool(calibration.claims and calibration.claims[0].supported))
        latencies.append((time.perf_counter() - started) * 1_000)

    metrics = aggregate_metrics(totals, rows)
    human = [row.human_supported for row in rows]
    agreement = sum(left == right for left, right in zip(human, judge_labels, strict=True)) / len(
        rows
    )
    prompt_path = Path("services/api/src/aegon_api/prompts/verify-v1.txt")
    hardware = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unreported",
    }
    return {
        "schema_version": "1.0",
        "git_sha": _git_sha(),
        "dataset_hash": dataset_hash,
        "profile": profile,
        "sample_count": len(rows),
        "judge": {
            "model": model,
            "model_version": model_version,
            "prompt_version": "verify-v1",
            "prompt_sha256": hashlib.sha256(prompt_path.read_bytes()).hexdigest(),
            "temperature": 0,
        },
        "metrics": metrics,
        "calibration": {
            "accuracy": agreement,
            "cohens_kappa": cohens_kappa(human, judge_labels),
        },
        "cost": {
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "cost_microusd": usage.cost_microusd,
            "monetary_cost_usd": usage.cost_microusd / 1_000_000,
            "ollama_cost_note": (
                "zero; electricity and hardware amortization excluded"
                if profile == "local"
                else None
            ),
        },
        "runtime": {"hardware": hardware, "p50_latency_ms": sorted(latencies)[len(latencies) // 2]},
    }


def compare(current: Mapping[str, object], baseline: Mapping[str, object]) -> list[str]:
    current_metrics = cast(Mapping[str, float], current["metrics"])
    baseline_metrics = cast(Mapping[str, float], baseline["metrics"])
    tolerances = {
        "faithfulness": 0.02,
        "answer_relevance": 0.05,
        "context_precision": 0.02,
        "context_recall": 0.02,
        "citation_precision": 0.02,
        "citation_recall": 0.02,
        "answerability_accuracy": 0.02,
    }
    failures = [
        f"{name} regressed by more than {tolerance:.2f}"
        for name, tolerance in tolerances.items()
        if baseline_metrics[name] - current_metrics[name] > tolerance
    ]
    if current_metrics["faithfulness"] < 0.92:
        failures.append("faithfulness is below 0.92")
    if current_metrics["citation_precision"] < 0.95:
        failures.append("citation precision is below 0.95")
    if current_metrics["false_refusal_rate"] > 0.05:
        failures.append("false-refusal rate exceeds 0.05")
    return failures


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def render_markdown(report: Mapping[str, object]) -> str:
    metrics = cast(Mapping[str, float], report["metrics"])
    calibration = cast(Mapping[str, float], report["calibration"])
    rows = [
        "# Generation evaluation",
        "",
        f"Profile: `{report['profile']}`; samples: {report['sample_count']}",
        "",
        "| Metric | Score |",
        "|---|---:|",
    ]
    rows.extend(
        f"| {name.replace('_', ' ').title()} | {value:.4f} |" for name, value in metrics.items()
    )
    rows.extend(
        [
            "",
            f"Judge calibration accuracy: {calibration['accuracy']:.4f}",
            f"Cohen's kappa: {calibration['cohens_kappa']:.4f}",
        ]
    )
    return "\n".join(rows) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("evaluations/generation/dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("evaluations/results"))
    parser.add_argument("--profile", choices=("ci", "local", "scheduled"), default="ci")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    profile = cast(Profile, args.profile)
    report = asyncio.run(evaluate(args.dataset, profile, args.limit))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"generation-{profile}.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / f"generation-{profile}.md").write_text(
        render_markdown(report), encoding="utf-8"
    )
    if args.baseline:
        baseline = cast(dict[str, object], json.loads(args.baseline.read_text(encoding="utf-8")))
        failures = compare(report, baseline)
        if failures:
            print("\n".join(f"FAIL: {failure}" for failure in failures))
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

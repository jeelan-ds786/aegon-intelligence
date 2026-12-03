# Generation evaluation

The generation evaluator uses the public Python documentation corpus from the retrieval
benchmark. Its [manifest](../../evaluations/generation/dataset/MANIFEST.json) pins the corpus,
100 questions, and [human labels](../../evaluations/generation/dataset/labels.json) by SHA-256.
The judge rubric is the production
[`verify-v1` prompt](../../services/api/src/aegon_api/prompts/verify-v1.txt); every report records
its version and content hash. The judge sees only a claim and its cited evidence, never a gold
answer or human label.

## Metrics

Let $C$ be generated claims, $S \subseteq C$ the claims the entailment judge supports, $R$ the
retrieved chunk IDs, $G$ the gold chunk IDs, and $A$ the cited chunk IDs.

- **Faithfulness** is $|S|/|C|$. A correct empty answer to an unanswerable question scores 1;
  an empty answer to an answerable question is separately penalized as a false refusal.
- **Answer relevance** is the fraction of non-stopword question tokens present in the answer.
  This deterministic CI proxy is intentionally narrower than semantic relevance.
- **Context precision** is $|R \cap G|/|R|$.
- **Context recall** is $|R \cap G|/|G|$.
- **Citation precision** is $|A \cap G|/|A|$.
- **Citation recall** is $|A \cap G|/|G|$.
- **Answerability accuracy** is the fraction of rows where answerable questions are answered and
  unanswerable questions are refused.
- **False-refusal rate** is refused answerable rows divided by answerable rows.

When both compared sets are empty, precision or recall is 1; when only the prediction set is
empty, it is 0. Metrics are macro-averaged over rows. The merge gates require faithfulness
$\ge 0.92$, citation precision $\ge 0.95$, and false-refusal rate $\le 0.05$. The comparator also
blocks a regression beyond the per-metric tolerances encoded in the runner.

Judge agreement uses Cohen's kappa:

$$
\kappa = \frac{p_o-p_e}{1-p_e}
$$

where $p_o$ is observed agreement and $p_e$ is agreement expected from the two label marginals.
The committed [100-row calibration report](../../evaluations/results/generation-calibration.json)
has balanced supported/unsupported labels. Its $\kappa=1.0$ applies only to `FakeLlm` over these
deliberately simple fixtures; it is not evidence of real-model judge accuracy.

## Profiles

The required PR gate is deterministic, offline, and stratified across supported,
unsupported-answerable, and unanswerable examples:

```bash
make evaluate-generation
```

It compares 20 rows with the committed
[CI baseline](../../evaluations/results/generation-baseline.json). The report includes the git
SHA, dataset hash, model/version, rubric hash, token counts, and cost.

The opt-in local profile calls only the loopback Ollama endpoint accepted by `OllamaClient`:

```bash
AEGON_OLLAMA_MODEL=qwen3:8b \
AEGON_OLLAMA_MODEL_DIGEST=sha256:REPLACE_ME \
.venv/bin/python -m evaluations.generation.runner \
  --profile local --limit 30 --output-dir evaluations/results/local
```

Ollama monetary cost is recorded as zero, with a note that electricity and hardware
amortization are excluded. Reports also record OS, architecture, processor, model tag/digest,
token counts, and runtime latency.

The scheduled workflow exchanges GitHub OIDC for a short-lived Google access token through
Workload Identity Federation, runs all 100 rows with the explicitly configured Gemini model,
and uploads a git-SHA-named artifact. It has no provider fallback. Gemini token prices are
supplied in micro-US dollars per million tokens so the report can state run cost. Scheduled
reports are observations and never replace the deterministic PR baseline automatically.

## Calibration limits

The calibration set is English-only, documentation-focused, and uses verbatim positive claims
plus a fixed unsupported negative claim. This makes failures attributable and CI deterministic,
but understates paraphrase, ambiguity, domain, verbosity, and position biases. A real-model
report must be reviewed for false positives and false negatives before changing a gate. Dataset,
rubric, or model-version changes require a new content-addressed artifact rather than rewriting
an existing result.
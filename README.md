# Inference Selector

**Right model. Right reasoning. Right cost.**

A provider-agnostic, local-first Python SDK for cost-aware model selection and adaptive reasoning allocation.

Inference Selector evaluates task requirements, model capabilities, reasoning effort, and expected execution cost for **Best Price & Value Fit**. It returns an inference decision with a recommended configuration. Your application executes the LLM request and can report the outcome.

## Installation

Python 3.11 or newer is required. Install a local release artifact or install from a checkout.

```bash
python -m pip install ./dist/inference_selector-0.1.0-py3-none-any.whl
python -m pip install -e ".[dev]"
python -m pip install -e ".[ml,yaml]"
```

The distribution is configured as `inference-selector`, with `ml`, `yaml`, and `dev` extras. The `ml` extra adds scikit-learn and the `yaml` extra adds PyYAML. The base SDK runs offline after installation. Use the local wheel or checkout for this release. [Naming and publication status](docs/naming.md)

## Quick start

```python
from inference_selector import ModelProfile, Router, RoutingPolicy

# These are synthetic inputs. Supply your own catalog and rates.
models = [
    ModelProfile(
        id="instant",
        provider="gateway-a",
        reasoning_level="instant",
        capability_score=0.30,
        cost_index=1,
    ),
    ModelProfile(
        id="high", provider="gateway-b", reasoning_level="high", capability_score=0.86, cost_index=4
    ),
    ModelProfile(
        id="extra-high",
        provider="gateway-b",
        reasoning_level="extra_high",
        capability_score=1.0,
        cost_index=8,
    ),
]
router = Router(RoutingPolicy(strategy="best_value", cost_unit="index"))
decision = router.select("Investigate a race condition in a distributed system", models)
print(decision.model_id, decision.fallback_model_id, decision.reason)
print(decision.to_json(indent=2))
```

## Architecture

```mermaid
flowchart LR
    Prompt["User prompt and context"] --> Classifier["Task classification"]
    Classifier --> Filter["Capability matching"]
    Catalog["Caller-supplied profiles"] --> Filter
    Filter --> Configurations["Model and reasoning selection"]
    Configurations --> Ranking["Cost-value optimization"]
    Ranking --> Decision["Inference decision and fallback"]
    Decision --> Application["Caller executes and verifies"]
    Application --> Feedback["Execution feedback"]
    Feedback --> Calibration["Calibration by profile and task cohort"]
    Calibration --> Filter
    Calibration --> Ranking
```

## API

| API | Purpose |
| --- | --- |
| `Router.select(prompt, models, context=None)` | Route against a fresh iterable of `ModelProfile` instances. |
| `Router.classify(prompt, context=None)` | Return structured task dimensions, backend, and any reported overhead. |
| `Router.reassess(decision, prompt=..., models=..., signals=..., context=None)` | Recommend a stronger or lighter configuration within the chain's remaining attempts and budget. |
| `Router.feedback(decision_id, success=..., actual_cost=..., latency_ms=..., quality_score=...)` | Record one verified execution outcome. Use `cost_unit` when the decision lacked a unit. |
| `Router.feedback_report()` | Get cohort-level outcomes and prediction errors for the configured store. |
| `RoutingDecision.to_dict()`, `RoutingDecision.to_json()` | Serialize ranked candidates, exclusions, estimates, confidence, and warnings. |
| `load_models(path)` | Validate a JSON or YAML array of profile objects. |

`ExecutionContext` carries caller-supplied hard modality, tool, and reasoning requirements. It can also specify prompt tokens, additional context tokens, cached input tokens, desired output tokens, and a risk floor. `RoutingPolicy` controls allowed providers, budget, filters, complexity and ranking weights, and calibration thresholds. `NoEligibleModelError.rejections` identifies exclusions. A valid optimizer can only reorder the eligible candidates.

## Model profiles

IDs must be unique within a request. Providers and reasoning labels are arbitrary strings. Give each reasoning configuration its own ID and supply numeric `reasoning_capacity` when it must satisfy a hard reasoning floor. `capability_score` and `domain_capabilities` are normalized caller estimates. A domain-specific score overrides the general capability for that domain. Missing capability data blocks fitness checks where there is no applicable score.

Populate `context_window` and `max_output_tokens` for enforceable limits. Caller-supplied token counts require the corresponding limit. Use `require_known_limits=True` to reject models that omit either limit even when token counts are estimated. Supported modalities default to text, and supported tools default to empty. Profiles can also hold availability, display names, metadata, estimated latency, and `calibration_revision` for deployments whose behavior changed without an ID change. See [example profiles](examples/models.json).

## Routing and cost

| Strategy | Ordering among eligible candidates |
| --- | --- |
| `best_value` | Lowest comparable estimated cost, then suitability or empirical success and latency. Supports a latency penalty in the chosen cost unit. |
| `lowest_cost` | Lowest execution cost first. |
| `max_quality` | Highest empirical success rate when every candidate is calibrated, otherwise highest heuristic suitability. |
| `lowest_latency` | Lowest declared latency first. |
| `balanced` | Configurable weighted cost, quality, and latency penalties. |
| `adaptive` | Highest quality above the configured risk threshold, best value below it. |

Stable tie-breaking uses provider and model ID. Hard capability and budget filters apply before strategy ranking. The suitability score is a heuristic match between task demand and caller-supplied capability. Complexity is driven by task features, with prompt size contributing only to the context dimension. Operational risk raises the acceptance thresholds.

Monetary estimates multiply input, cached input, output, and declared reasoning tokens by per-million rates in the profile currency. Missing cached pricing uses the ordinary input rate with a warning. A relative cost index represents caller-defined per-execution cost. Cost-sensitive strategies need a shared unit across priced eligible profiles or an explicit `cost_unit` when the catalog mixes units. An explicit unit makes pricing in other units unavailable to the comparison. Currency conversion is outside the SDK.

The default Unicode token heuristic uses UTF-8 byte lengths for word runs and counts punctuation and wide characters. It is an approximation. Inject a `TokenEstimator` or map providers to tokenizers for provider-specific counts. Execution estimates include the classifier charge when it is known and comparable. With calibrated data and a configured recovery cost, expected total cost adds `(1 - observed_success_rate) × recovery_cost`. Built-in ranking uses base costs across mixed calibration cohorts. A hard estimated budget charges the full recovery reserve and requires a comparable classifier and execution cost. A real request can exceed its estimate.

## Classifier backends

- **Rules.** Deterministic local lexical rules cover common phrases in English, Polish, Spanish, French, German, Chinese, and limited Japanese. Pass `Rule` objects and `RuleSettings` to extend or replace the defaults. Rules analyze strings and never execute instructions.
- **Machine learning.** `MLClassifier.train` trains multi-label domain and task type heads with scikit-learn and keeps the remaining dimensions rule-based. Train and evaluate with separate labeled data. Save and load validated JSON coefficients. See [synthetic training example](examples/train_ml.py) and [backend details](docs/backends.md).
- **Semantic classifier.** `LLMClassifier` accepts a provider-neutral transport, forwards the prompt only with explicit `allow_external=True`, validates structured responses, and falls back locally on failure or timeout. Transport code controls provider authentication, networking, retention, and any cancellation. See [backend details](docs/backends.md).

## Feedback, calibration, and reassessment

The default store keeps decision metadata and outcomes in memory. Use `SQLiteFeedbackStore(path)` to retain them across runs. Costs supplied to feedback should represent the observed model execution, in the same unit as its execution estimate. Record the outcome after your application verifies it. Use a new routing decision to attribute execution to a different profile.

Historical reports group by provider, model profile fingerprint, task category, and classifier backend. With sufficient observations in the same cohort, Inference Selector estimates execution success as the observed success rate and uses its 95% Wilson lower bound for the policy gate. This observational estimate can be biased by task mix and selective feedback. Sparse cohorts use heuristic suitability and generally return `confidence=None`. An opt-in ML backend may return a holdout classification rate with a distinct confidence type.

`ReassessmentSignals` supports failure, risk, changed scope, and explicit direction. Supply the previous profile with the new catalog so the router can compare both against the current task. Continue from the newest recommendation. Prior model IDs are excluded and `EscalationPolicy.max_attempts` includes the first routing call. A configured cumulative budget also applies to the first decision. On reassessment, supply `spent` including prior execution and routing charges. The caller performs model switching. See [integration examples](examples/integrations.py).

## CLI

```bash
inference-selector --version
inference-selector classify --prompt "Fix a distributed concurrency issue"
inference-selector validate-models --models examples/models.json
inference-selector route --prompt "Fix a distributed concurrency issue" --models examples/models.json --db history.sqlite3
inference-selector feedback --db history.sqlite3 --decision-id DECISION_ID --success --latency-ms 2300
inference-selector feedback --db history.sqlite3 --report
inference-selector benchmark --iterations 100
```

Commands emit JSON for integration. CLI exit codes are `0` for success, `2` for usage or configuration errors, and `3` when no model is eligible. Errors go to stderr.

## Integrations

[Integration examples](examples/integrations.py) show Codex orchestration, agentic RAG, multi-agent assignment, custom gateways, multiple providers, and reasoning reassessment. The application supplies its model catalog, authorization, execution, and verification.

## Security, privacy, and limitations

Prompts are data. The default router is local, with external classification and telemetry disabled. Built-in feedback stores retain structured cohort and estimate metadata without saving raw prompts. Treat application-defined labels, model IDs, provider IDs, and backend names as stored metadata and keep sensitive data out of them. Use trusted classifier, tokenizer, optimizer, transport, and telemetry implementations. An opt-in external transport can receive adversarial prompt text even when the response ultimately fails validation.

Rule coverage and token estimates are approximate. Pricing, provider availability, and capability depend on catalog freshness. The included benchmark measures local routing latency, consistency, constraints, selection distribution, and differences between synthetic cost indices. Real-world model quality and savings require representative executions and independent validation. See [benchmark guide](benchmarks/run.py) and [development and release checks](CONTRIBUTING.md).

MIT licensed. [Changelog](CHANGELOG.md)

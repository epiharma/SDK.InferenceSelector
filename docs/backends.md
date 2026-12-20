# Classifier and optimizer interfaces

An application-provided classifier implements `classify(prompt, context) -> ClassificationResult`. Use stable taxonomy labels across requests. If classification logic changes, choose a new backend identifier to isolate outcome cohorts. Router merging always preserves explicit caller modality, tool, output, and operational risk requirements. Routing policy comes from the caller.

## Semantic adapter

```python
from inference_selector import Router
from inference_selector.classifiers.llm import LLMClassifier, LLMResponse
from inference_selector.schemas import CostQuote


def classify_with_provider(request, *, timeout_seconds):
    # Replace this local stub with your adapter. Keep request.instructions and
    # request.prompt in separate provider message fields.
    raise ConnectionError("Demo transport unavailable")


backend = LLMClassifier(
    classify_with_provider,
    allow_external=True,
    timeout_seconds=2,
    attempt_cost=CostQuote(amount=0, unit="USD"),  # Local stub has no billable overhead.
    backend_name="semantic-v1",
)
result = Router(classifier=backend).classify("Design the architecture for a regional message bus")
```

Return an `LLMResponse` containing a JSON string or mapping that conforms to `request.response_schema` and an optional `CostQuote`. The classifier shares the prompt and schema with the opt-in transport, while execution context stays local. In production, supply the observed charge in the response or a documented per-attempt estimate. Without a quote, the router flags unknown overhead. The caller-side timeout bounds waiting for the transport. Implement cancellation and timeouts in the transport too, since an in-flight call can continue after fallback. A classifier instance allows one active external call at a time.

## ML training and persistence

```bash
python -m pip install -e ".[ml]"
python examples/train_ml.py --save demo-model.json
```

Load snapshots with `MLClassifier.load("demo-model.json")`. Training fits one binary logistic head for each domain and task type using character n-grams. Evaluation reports exact label-set match and micro F1. Optional confidence is the observed exact-match rate for the predicted margin bucket after at least 30 distinct held-out examples land in that bucket. Treat it as a bucket-level classification statistic. Use an additional independent test set when publishing evaluation results.

## Other injection points

`TokenEstimator` exposes a descriptive `name` and `count_tokens(text, model)`. `Optimizer.rank(candidates, policy, task)` returns a permutation of the eligible, immutable candidate records. Select it with `Router(policy=RoutingPolicy(strategy="custom"), optimizer=...)`. For custom cost comparisons, set the policy's cost unit and check that all compared quantities use it. `FeedbackStore` and `TelemetrySink` can be implemented for a caller-owned environment. They receive structured metadata.

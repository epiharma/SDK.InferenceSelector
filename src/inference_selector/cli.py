import argparse
import json
import sqlite3
import sys
from collections.abc import Sequence

from pydantic import ValidationError

from . import __version__
from .benchmark import run_benchmark
from .exceptions import NoEligibleModelError
from .feedback import SQLiteFeedbackStore
from .policies import BUILTIN_STRATEGIES, RoutingPolicy
from .registry import load_models
from .router import Router

_COMMAND = "inference-selector"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=_COMMAND, description="Local LLM routing recommendations. Outputs JSON."
    )
    parser.add_argument("--version", action="version", version=f"{_COMMAND} {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    route = commands.add_parser("route", help="Rank models for a prompt")
    route.add_argument("--prompt", required=True)
    route.add_argument("--models", required=True)
    route.add_argument("--strategy", choices=sorted(BUILTIN_STRATEGIES), default="best_value")
    route.add_argument("--cost-unit", help="A currency such as USD or the relative unit index")
    route.add_argument("--max-budget", type=float)
    route.add_argument("--db", help="Persist decision metadata for later feedback")

    classify = commands.add_parser("classify", help="Classify a prompt locally")
    classify.add_argument("--prompt", required=True)
    validate = commands.add_parser("validate-models", help="Check JSON or YAML profiles")
    validate.add_argument("--models", required=True)
    benchmark = commands.add_parser("benchmark", help="Run the synthetic routing benchmark")
    benchmark.add_argument("--iterations", type=int, default=100)
    feedback = commands.add_parser(
        "feedback", help="Record an outcome or report historical results"
    )
    feedback.add_argument("--db", required=True)
    mode = feedback.add_mutually_exclusive_group(required=True)
    mode.add_argument("--report", action="store_true")
    mode.add_argument("--decision-id")
    outcome = feedback.add_mutually_exclusive_group()
    outcome.add_argument("--success", dest="success", action="store_true", default=None)
    outcome.add_argument("--failure", dest="success", action="store_false")
    feedback.add_argument("--actual-cost", type=float)
    feedback.add_argument("--cost-unit")
    feedback.add_argument("--latency-ms", type=float)
    feedback.add_argument("--quality-score", type=float)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    result: dict[str, object]
    try:
        if args.command == "route":
            policy = RoutingPolicy(
                strategy=args.strategy, cost_unit=args.cost_unit, max_budget=args.max_budget
            )
            profiles = load_models(args.models)
            store = SQLiteFeedbackStore(args.db) if args.db else None
            result = (
                Router(policy, feedback_store=store)
                .select(args.prompt, profiles)
                .model_dump(mode="json")
            )
        elif args.command == "classify":
            result = Router().classify(args.prompt).model_dump(mode="json")
        elif args.command == "validate-models":
            profiles = load_models(args.models)
            result = {
                "valid": True,
                "count": len(profiles),
                "model_ids": [model.id for model in profiles],
            }
        elif args.command == "benchmark":
            result = run_benchmark(args.iterations)
        else:
            if args.report and any(
                value is not None
                for value in (
                    args.success,
                    args.actual_cost,
                    args.cost_unit,
                    args.latency_ms,
                    args.quality_score,
                )
            ):
                parser.error("--report cannot be combined with outcome options")
            if not args.report and args.success is None:
                parser.error("feedback recording requires --success or --failure")
            router = Router(feedback_store=SQLiteFeedbackStore(args.db))
            if args.report:
                result = {"cohorts": router.feedback_report()}
            else:
                router.feedback(
                    args.decision_id,
                    success=args.success,
                    actual_cost=args.actual_cost,
                    cost_unit=args.cost_unit,
                    latency_ms=args.latency_ms,
                    quality_score=args.quality_score,
                )
                result = {"recorded": True, "decision_id": args.decision_id}
    except NoEligibleModelError as exc:
        print(
            json.dumps(
                {
                    "error": str(exc),
                    "rejected_candidates": [
                        item.model_dump(mode="json") for item in exc.rejections
                    ],
                }
            ),
            file=sys.stderr,
        )
        return 3
    except ValidationError as exc:
        details = exc.errors(include_input=False, include_context=False, include_url=False)
        print(json.dumps({"error": "Invalid input", "details": details}), file=sys.stderr)
        return 2
    except (ValueError, OSError, sqlite3.Error) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0

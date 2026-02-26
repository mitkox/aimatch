from __future__ import annotations

import argparse
import json
from pathlib import Path

from .io import (
    load_ground_truth,
    load_predictions_jsonl,
    load_profiles_jsonl,
    save_predictions_jsonl,
)
from .metrics import best_recall_at_precision, evaluate_curve, precision_from_rates
from .pipeline import AIMatchConfig, AIMatchPipeline


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return _run_command(args)
    if args.command == "eval":
        return _eval_command(args)
    parser.print_help()
    return 1


def _run_command(args: argparse.Namespace) -> int:
    queries = load_profiles_jsonl(args.queries)
    candidates = load_profiles_jsonl(args.candidates)
    extractor_backend = args.extractor_backend
    reasoner_backend = args.reasoner_backend
    if args.use_local_llm:
        extractor_backend = "llm"
        reasoner_backend = "llm"

    config = AIMatchConfig(
        search_top_k=args.search_top_k,
        reason_top_k=args.reason_top_k,
        abstain_threshold=args.abstain_threshold,
        decision_threshold=args.decision_threshold,
        calibration=args.calibration,
        tournament_rounds=args.tournament_rounds,
        extractor_backend=extractor_backend,
        reasoner_backend=reasoner_backend,
        llm_base_url=args.llm_base_url,
        llm_model=args.llm_model,
        llm_api_key=args.llm_api_key,
        llm_timeout_seconds=args.llm_timeout_seconds,
        llm_temperature=args.llm_temperature,
        llm_max_tokens=args.llm_max_tokens,
        llm_max_concurrency=args.llm_max_concurrency,
        activity_log=args.activity_log,
        activity_log_every=args.activity_log_every,
    )
    pipeline = AIMatchPipeline(config=config)
    predictions = pipeline.run(queries=queries, candidates=candidates)
    save_predictions_jsonl(args.output, predictions)
    print(f"Wrote {len(predictions)} predictions to {args.output}")

    if args.ground_truth:
        truth = load_ground_truth(args.ground_truth)
        points = evaluate_curve(predictions, truth)
        best = best_recall_at_precision(points, args.target_precision)
        if best:
            print(
                f"Best recall @ precision>={args.target_precision:.2f}: "
                f"{best.recall:.4f} (threshold={best.threshold:.4f})"
            )
            for pi in (0.5, 0.1, 0.01):
                prec = precision_from_rates(best.tpr, best.fmr, best.fpir, pi=pi)
                print(f"Estimated precision for pi={pi:.2f}: {prec:.4f}")
        else:
            print(f"No operating point reached precision>={args.target_precision:.2f}.")
    return 0


def _eval_command(args: argparse.Namespace) -> int:
    predictions = load_predictions_jsonl(args.predictions)
    truth = load_ground_truth(args.ground_truth)
    points = evaluate_curve(predictions, truth)
    best = best_recall_at_precision(points, args.target_precision)

    if best is None:
        print(f"No operating point reached precision>={args.target_precision:.2f}.")
        return 2

    summary = {
        "target_precision": args.target_precision,
        "threshold": best.threshold,
        "precision": best.precision,
        "recall": best.recall,
        "tpr": best.tpr,
        "fmr": best.fmr,
        "fpir": best.fpir,
    }
    if args.output:
        dest = Path(args.output)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Wrote evaluation summary to {args.output}")
    else:
        print(json.dumps(summary, indent=2))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AIMatch ESRC reference implementation")
    sub = parser.add_subparsers(dest="command")

    run_parser = sub.add_parser("run", help="Run AIMatch pipeline on query/candidate profiles.")
    run_parser.add_argument("--queries", required=True, help="Query profiles JSONL file.")
    run_parser.add_argument("--candidates", required=True, help="Candidate profiles JSONL file.")
    run_parser.add_argument("--output", required=True, help="Output predictions JSONL file.")
    run_parser.add_argument(
        "--calibration",
        choices=("direct", "swiss"),
        default="direct",
        help="Calibration strategy.",
    )
    run_parser.add_argument(
        "--extractor-backend",
        choices=("heuristic", "llm"),
        default="heuristic",
        help="Extraction backend.",
    )
    run_parser.add_argument(
        "--reasoner-backend",
        choices=("heuristic", "llm"),
        default="heuristic",
        help="Reasoning backend.",
    )
    run_parser.add_argument(
        "--use-local-llm",
        action="store_true",
        help="Shortcut to use local vLLM model for both extraction and reasoning.",
    )
    run_parser.add_argument("--llm-base-url", default="http://localhost:8000/v1")
    run_parser.add_argument("--llm-model", default="mitko")
    run_parser.add_argument("--llm-api-key", default=None)
    run_parser.add_argument("--llm-timeout-seconds", type=float, default=30.0)
    run_parser.add_argument("--llm-temperature", type=float, default=0.0)
    run_parser.add_argument("--llm-max-tokens", type=int, default=400)
    run_parser.add_argument(
        "--llm-max-concurrency",
        type=int,
        default=8,
        help="Max parallel LLM requests for extraction/reasoning.",
    )
    run_parser.add_argument(
        "--activity-log",
        action="store_true",
        help="Print stage/progress logs to stderr.",
    )
    run_parser.add_argument(
        "--activity-log-every",
        type=int,
        default=25,
        help="Log progress every N items in long stages.",
    )
    run_parser.add_argument("--search-top-k", type=int, default=100)
    run_parser.add_argument("--reason-top-k", type=int, default=15)
    run_parser.add_argument("--abstain-threshold", type=float, default=0.55)
    run_parser.add_argument("--decision-threshold", type=float, default=0.50)
    run_parser.add_argument("--tournament-rounds", type=int, default=15)
    run_parser.add_argument("--ground-truth", default=None, help="Optional ground truth JSONL.")
    run_parser.add_argument("--target-precision", type=float, default=0.95)

    eval_parser = sub.add_parser("eval", help="Evaluate predictions JSONL.")
    eval_parser.add_argument("--predictions", required=True)
    eval_parser.add_argument("--ground-truth", required=True)
    eval_parser.add_argument("--target-precision", type=float, default=0.95)
    eval_parser.add_argument("--output", default=None, help="Optional JSON output path.")
    return parser

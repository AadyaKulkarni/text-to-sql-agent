"""`t2sql-eval` - run one configuration of the agent against a benchmark.

Every measured configuration goes through this command, so the baseline, each
ablation and the gold-SQL check share one code path and their numbers are
comparable. Each run writes report.json, results.jsonl and summary.txt, which
are what the README's tables are generated from.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from t2sql import predictors
from t2sql.agent import Pipeline, PipelineConfig
from t2sql.agent.config import ABLATION_SEQUENCE, few_shot_sweep
from t2sql.compare import ComparisonConfig
from t2sql.datasets import DatasetError, load_dataset
from t2sql.providers import CachingProvider, build_provider
from t2sql.retrieval import TfIdfExamplePool
from t2sql.runner import Predictor, run_eval
from t2sql.subset import apply_manifest
from t2sql.types import Question

CONFIGS: dict[str, PipelineConfig] = {c.name: c for c in ABLATION_SEQUENCE}
CONFIGS.update({c.name: c for c in few_shot_sweep((1, 3, 5))})


def build_predictor(
    name: str,
    provider_spec: str,
    *,
    all_questions: list[Question],
    eval_questions: list[Question],
    cache_path: Path | None,
    cache_enabled: bool,
) -> tuple[Predictor, dict[str, object]]:
    """Return a predictor and the metadata to record with the run."""
    if name == "gold":
        # No model involved; the harness self-check.
        return predictors.gold_echo, {"predictor": "gold", "provider": "none"}

    if name not in CONFIGS:
        raise SystemExit(
            f"unknown configuration {name!r}. Available: gold, {', '.join(sorted(CONFIGS))}"
        )

    config = CONFIGS[name]
    provider = build_provider(provider_spec, cache_path=cache_path, cache_enabled=cache_enabled)

    retriever = None
    if config.few_shot_k > 0:
        # Pool is the split minus what is being evaluated. Raises on overlap.
        retriever = TfIdfExamplePool.from_split(all_questions, eval_questions)

    pipeline = Pipeline(provider, config, retriever)
    metadata: dict[str, object] = {
        "predictor": name,
        "provider": provider.name,
        "model": provider.model,
        "pipeline": config.describe(),
        "example_pool_size": retriever.size if retriever else 0,
    }
    return pipeline, metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="t2sql-eval", description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="extracted benchmark directory")
    parser.add_argument("--benchmark", choices=["bird", "spider"], default="bird")
    parser.add_argument(
        "--config",
        default="baseline",
        help="configuration to evaluate: gold, " + ", ".join(sorted(CONFIGS)),
    )
    parser.add_argument(
        "--provider",
        default="ollama/qwen2.5-coder:7b",
        help="provider spec, e.g. ollama/qwen2.5-coder:7b or anthropic/claude-haiku-4-5",
    )
    parser.add_argument("--subset", type=Path, default=None, help="subset manifest to restrict to")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--limit", type=int, default=None, help="evaluate only the first N (smoke test)"
    )
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--cache", type=Path, default=Path("runs/.cache/llm.sqlite"))
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument(
        "--allow-column-permutation",
        action="store_true",
        help="accept any column ordering (Spider-style); default is strict positional",
    )
    args = parser.parse_args(argv)

    try:
        all_questions = load_dataset(args.root, benchmark=args.benchmark)
    except DatasetError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    questions = all_questions
    scope = "full split"
    if args.subset is not None:
        manifest = json.loads(args.subset.read_text(encoding="utf-8"))
        questions = apply_manifest(all_questions, manifest)
        scope = f"subset {args.subset.name} (seed {manifest['seed']}, n={len(questions)})"
    if args.limit:
        questions = questions[: args.limit]
        scope += f" [limited to first {args.limit}]"

    predictor, metadata = build_predictor(
        args.config,
        args.provider,
        all_questions=all_questions,
        eval_questions=questions,
        cache_path=None if args.no_cache else args.cache,
        cache_enabled=not args.no_cache,
    )

    run_name = args.run_name or f"{args.benchmark}-{args.config}"
    output_dir = args.output_dir or Path("runs") / run_name
    print(f"evaluating '{args.config}' on {len(questions)} questions [{scope}]")
    if metadata.get("model"):
        print(f"provider: {metadata['provider']} / {metadata['model']}")

    report, _ = run_eval(
        questions,
        predictor,
        run_name=run_name,
        comparison=ComparisonConfig(allow_column_permutation=args.allow_column_permutation),
        timeout_seconds=args.timeout,
        output_dir=output_dir,
        extra_config={"benchmark": args.benchmark, "scope": scope, **metadata},
        progress=True,
    )

    # A run served largely from cache is replaying earlier measurements.
    if isinstance(predictor, Pipeline) and isinstance(predictor.provider, CachingProvider):
        cache = predictor.provider
        if cache.hits:
            print(
                f"\nnote: {cache.hits}/{cache.hits + cache.misses} responses served from cache "
                f"({cache.hit_rate:.0%}); latencies for those are replayed from the original calls"
            )

    print()
    print(report.format_table())
    print(f"\nwritten to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

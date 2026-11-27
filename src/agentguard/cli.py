"""Command line interface: ``agentguard serve`` and ``agentguard bench``."""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="agentguard", description="AgentGuard agent harness")
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser("serve", help="start the API (and dashboard if it has been built)")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true", help="auto-reload on code changes (development)")

    bench = commands.add_parser("bench", help="run a repeatable benchmark and compare agents")
    bench.add_argument("--dataset", default="core")
    bench.add_argument("--repeats", type=int, default=5)
    bench.add_argument("--seed", type=int, default=1, help="seed of the simulated models")
    bench.add_argument("--benchmarks-dir", type=Path, default=Path("benchmarks"))
    bench.add_argument("--output", type=Path, default=Path("benchmarks/results"))
    bench.add_argument("--model", action="append", default=[], metavar="PROVIDER:MODEL",
                       help="also evaluate a real model, e.g. openai:gpt-4o-mini (repeatable)")

    args = parser.parse_args(argv)
    if args.command == "serve":
        import uvicorn

        uvicorn.run("agentguard.api.app:app_factory", factory=True, host=args.host, port=args.port,
                    reload=args.reload)
    else:
        from agentguard.benchmark import run_sync, save_report, to_markdown

        report = run_sync(dataset_name=args.dataset, repeats=args.repeats, seed=args.seed,
                          real_models=args.model, benchmarks_dir=args.benchmarks_dir)
        print(to_markdown(report))
        json_path, md_path = save_report(report, args.output)
        print(f"\nSaved {json_path} and {md_path}")
        print("Note: sim-* agents are simulated models; they measure the harness, not real LLM quality.")


if __name__ == "__main__":
    main()

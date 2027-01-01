import argparse
import asyncio
from pathlib import Path

from .cases import _prepare
from .runner import BenchmarkRunner
from .scenarios import _read_scenarios


def main():
    parser = argparse.ArgumentParser(
        description="Prepare and evaluate offline advertising diagnostics"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "diagnose", "run", "score"):
        command = commands.add_parser(name)
        command.add_argument("--workspace", type=Path, required=True)
        if name == "diagnose":
            command.add_argument("--case-id", required=True)
        elif name == "prepare":
            command.add_argument(
                "--scenarios", type=Path, default=Path("benchmarks/scenarios.yaml")
            )
        elif name == "score":
            command.add_argument("--baseline-workspace", type=Path)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    if workspace.is_relative_to(Path.cwd().resolve()):
        parser.error("--workspace must be outside the source checkout")
    runner = BenchmarkRunner(workspace)
    if args.command == "prepare":
        result = _prepare(workspace, _read_scenarios(args.scenarios))
    elif args.command == "diagnose":
        result = asyncio.run(
            runner._diagnose(args.case_id), loop_factory=asyncio.SelectorEventLoop
        )
    elif args.command == "run":
        result = asyncio.run(runner.run(), loop_factory=asyncio.SelectorEventLoop)
    else:
        result = runner._score(
            args.baseline_workspace.resolve() if args.baseline_workspace else None
        )
    print(result)


if __name__ == "__main__":
    main()

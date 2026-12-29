"""Compile the pipeline to a package file and/or submit a run to a Kubeflow endpoint.

Examples:
    python -m health_habits.kubeflow.runner compile
    KFP_HOST=https://kfp.example.com python -m health_habits.kubeflow.runner submit \
        --experiment health-habits --min-roc-auc 0.85
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from health_habits.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

DEFAULT_PACKAGE_PATH = PROJECT_ROOT / "kubeflow" / "health_habits_pipeline.yaml"


def compile_pipeline(output_path: Path = DEFAULT_PACKAGE_PATH) -> Path:
    from kfp import compiler

    from health_habits.kubeflow.pipeline import health_habits_pipeline

    output_path.parent.mkdir(parents=True, exist_ok=True)
    compiler.Compiler().compile(pipeline_func=health_habits_pipeline, package_path=str(output_path))
    logger.info("Compiled pipeline to %s", output_path)
    return output_path


def submit_run(
    package_path: Path,
    host: str,
    experiment: str,
    run_name: str | None,
    arguments: dict,
    namespace: str | None,
):
    from kfp.client import Client

    client = Client(host=host, namespace=namespace)
    result = client.create_run_from_pipeline_package(
        pipeline_file=str(package_path),
        arguments=arguments,
        run_name=run_name,
        experiment_name=experiment,
    )
    logger.info("Submitted run %s to experiment '%s'", result.run_id, experiment)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="health-habits-kfp", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    compile_cmd = sub.add_parser("compile", help="Write the pipeline package YAML")
    compile_cmd.add_argument("--output", type=Path, default=DEFAULT_PACKAGE_PATH)

    submit_cmd = sub.add_parser("submit", help="Compile (if needed) and start a run")
    submit_cmd.add_argument("--package", type=Path, default=DEFAULT_PACKAGE_PATH)
    submit_cmd.add_argument("--host", default=os.environ.get("KFP_HOST"), help="Pipelines API URL (or set KFP_HOST)")
    submit_cmd.add_argument("--namespace", default=os.environ.get("KFP_NAMESPACE"))
    submit_cmd.add_argument("--experiment", default="health-habits")
    submit_cmd.add_argument("--run-name", default=None)
    submit_cmd.add_argument("--config-path", default=None, help="Config path inside the container image")
    submit_cmd.add_argument("--min-roc-auc", type=float, default=0.8)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s %(message)s")
    args = build_parser().parse_args(argv)

    if args.command == "compile":
        compile_pipeline(args.output)
        return 0

    if not args.host:
        logging.error("No Pipelines host given. Pass --host or set KFP_HOST.")
        return 1
    if not args.package.exists():
        compile_pipeline(args.package)

    from health_habits.kubeflow.components import CONFIG_PATH

    arguments = {"config_path": args.config_path or CONFIG_PATH, "min_roc_auc": args.min_roc_auc}
    submit_run(args.package, args.host, args.experiment, args.run_name, arguments, args.namespace)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

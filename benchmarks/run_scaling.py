"""Run the Stage 3 pteval batch-size scaling benchmark.

The script finds the largest OOM-free batch size with
``get_max_batch_size`` and measures latency and throughput across a batch
sweep with ``sweep_batch_sizes``. It writes ``scaling_results.json`` so
``merge_results.py`` can build Table 5.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

_BENCH_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _BENCH_DIR.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path and _SRC_DIR.is_dir():
    sys.path.insert(0, str(_SRC_DIR))
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

from models import VOCAB_SIZE, get_model_registry  # noqa: E402

from pteval import (  # noqa: E402
    __version__,
    get_max_batch_size,
    sweep_batch_sizes,
)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(_json_safe(payload), handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.remove(tmp_name)
        except OSError:
            pass
        raise


def _read_json_if_exists(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _parse_int_list(value: str) -> List[int]:
    sizes: List[int] = []
    for item in value.split(","):
        text = item.strip()
        if not text:
            continue
        number = int(text)
        if number < 1:
            raise argparse.ArgumentTypeError("batch sizes must be >= 1")
        if number not in sizes:
            sizes.append(number)
    if not sizes:
        raise argparse.ArgumentTypeError("at least one batch size is required")
    return sizes


def _parse_models(value: Optional[str]) -> List[str]:
    if value is None:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def _build_model_and_input(
    model_name: str,
    spec: Tuple[Any, Any, str, bool],
    seed: int,
) -> Tuple[torch.nn.Module, Any, str, str]:
    del model_name
    model_fn, shape_fn, family, _dtype_supported = spec
    torch.manual_seed(seed)
    model, source = model_fn()
    model = model.eval()
    shape = tuple(int(dim) for dim in shape_fn(1))
    if family == "sequence_transformer":
        inputs = torch.randint(
            0, VOCAB_SIZE, shape, generator=torch.Generator().manual_seed(seed),
            dtype=torch.long,
        )
    else:
        inputs = torch.randn(shape, generator=torch.Generator().manual_seed(seed))
    return model, inputs, family, source


def _device_available(device: str) -> bool:
    try:
        parsed = torch.device(device)
    except (RuntimeError, TypeError, ValueError):
        return False
    if parsed.type == "cpu":
        return True
    if parsed.type == "cuda":
        if not torch.cuda.is_available():
            return False
        count = torch.cuda.device_count()
        return parsed.index is None or (0 <= parsed.index < count)
    if parsed.type == "mps":
        mps = getattr(torch.backends, "mps", None)
        return bool(mps is not None and mps.is_available())
    if parsed.type == "xpu":
        xpu = getattr(torch, "xpu", None)
        return bool(xpu is not None and xpu.is_available())
    return False


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the pteval Stage 3 batch-size scaling benchmark."
    )
    parser.add_argument("--device", default="cpu", help="Device. Defaults to cpu.")
    parser.add_argument(
        "--models",
        default=None,
        help="Comma-separated model names. Defaults to the full registry.",
    )
    parser.add_argument(
        "--batch-sizes",
        type=_parse_int_list,
        default=None,
        help="Comma-separated positive batch sizes. Defaults to 1,2,4,8,16,32.",
    )
    parser.add_argument(
        "--max-batch-size",
        dest="max_batch_size",
        type=int,
        default=64,
        help="Upper bound for get_max_batch_size. Defaults to 64.",
    )
    parser.add_argument(
        "--frequency",
        type=int,
        default=25,
        help="Timed runs per batch point. Defaults to 25.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Warmup runs per batch point. Defaults to 5.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--smoke", action="store_true", help="Use tiny smoke setup.")
    parser.add_argument(
        "--strict-models",
        dest="strict_models",
        action="store_true",
        default=None,
        help="Refuse fallback architectures under real model names.",
    )
    parser.add_argument(
        "--no-strict-models",
        dest="strict_models",
        action="store_false",
        default=None,
        help="Allow fallback models and record model_source='fallback'.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Load completed models from scaling_results.json and skip them.",
    )
    parser.add_argument(
        "--time-budget-s",
        dest="time_budget_s",
        type=float,
        default=None,
        help="Soft wall-clock budget in seconds.",
    )
    parser.add_argument(
        "--output-dir",
        default="benchmarks/results_scaling",
        help="Directory for scaling_results.json.",
    )
    return parser


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.smoke:
        args.device = "cpu"
        args.batch_sizes = [1, 2]
        args.max_batch_size = 4
        args.frequency = 3
        args.warmup = 1
    if args.batch_sizes is None:
        args.batch_sizes = [1, 2, 4, 8, 16, 32]
    if args.frequency < 1:
        raise SystemExit("--frequency must be >= 1")
    if args.warmup < 0:
        raise SystemExit("--warmup must be >= 0")
    if args.frequency <= args.warmup:
        raise SystemExit("--frequency must be greater than --warmup")
    if args.max_batch_size < 1:
        raise SystemExit("--max-batch-size must be >= 1")
    args.device = str(args.device).lower()
    if not _device_available(args.device):
        parser.error(f"Device '{args.device}' is not available.")
    return args


def _run(args: argparse.Namespace) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    strict_models = (
        not bool(args.smoke)
        if args.strict_models is None
        else bool(args.strict_models)
    )
    registry = get_model_registry(smoke=bool(args.smoke))
    requested_models = _parse_models(args.models)
    if requested_models:
        unknown = [name for name in requested_models if name not in registry]
        if unknown:
            logging.error(
                "Unknown model(s): %s. Available: %s.",
                ", ".join(unknown),
                ", ".join(registry),
            )
            return 2
        registry = {name: registry[name] for name in requested_models}
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "scaling_results.json"
    existing_payload = (
        _read_json_if_exists(results_path) if args.resume else {}
    )
    existing_results = existing_payload.get("results")
    results: List[Dict[str, Any]] = [
        item for item in existing_results if isinstance(item, dict)
    ] if isinstance(existing_results, list) else []
    completed = {
        (str(item.get("model")), str(item.get("device")))
        for item in results
    }
    started = time.monotonic()
    budget = getattr(args, "time_budget_s", None)
    deadline: Optional[float] = None
    margin = 0.0
    if budget is not None:
        budget_s = max(0.0, float(budget))
        deadline = started + budget_s
        margin = min(5.0, max(0.0, 0.05 * budget_s))
    budget_reached = False
    skipped_models: List[Dict[str, Any]] = []

    def build_payload() -> Dict[str, Any]:
        return {
            "metadata": {
                "pteval_version": __version__,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "config": {
                    "smoke": bool(args.smoke),
                    "device": args.device,
                    "models": list(registry),
                    "batch_sizes": list(args.batch_sizes),
                    "max_batch_size": args.max_batch_size,
                    "frequency": args.frequency,
                    "warmup": args.warmup,
                    "seed": args.seed,
                    "strict_models": strict_models,
                    "resume": bool(args.resume),
                    "time_budget_s": (
                        None if budget is None else float(budget)
                    ),
                },
                "budget_reached": budget_reached,
                "skipped_models": skipped_models,
                "elapsed_s": round(time.monotonic() - started, 3),
            },
            "results": results,
        }

    for model_name, spec in registry.items():
        key = (model_name, str(args.device))
        if args.resume and key in completed:
            logging.info("Resuming: skipping completed model=%s", model_name)
            continue
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= margin:
                budget_reached = True
                skipped_models.append(
                    {
                        "model": model_name,
                        "device": args.device,
                        "reason": "time_budget",
                    }
                )
                logging.info(
                    "Time budget reached; skipping model=%s.", model_name
                )
                continue
        logging.info(
            "Scaling model=%s device=%s batch_sizes=%s",
            model_name,
            args.device,
            args.batch_sizes,
        )
        model: Any = None
        try:
            model, inputs, family, source = _build_model_and_input(
                model_name, spec, args.seed
            )
            if strict_models and source == "fallback":
                logging.error(
                    "Strict model mode refused fallback architecture for '%s'. "
                    "Install torchvision or timm, or pass --no-strict-models.",
                    model_name,
                )
                return 2
            max_batch_map = get_max_batch_size(
                model,
                inputs,
                device=args.device,
                max_batch_size=args.max_batch_size,
                ignore_oom=True,
                fancy_print=False,
            )
            max_batch = max_batch_map.get(model_name)
            if max_batch is None:
                max_batch = max_batch_map.get("model_1")
            swept = sweep_batch_sizes(
                {model_name: model},
                {model_name: inputs},
                batch_sizes=args.batch_sizes,
                device=args.device,
                max_batch_size=max(args.batch_sizes),
                frequency=args.frequency,
                skip_first=args.warmup,
                skip_last=0,
                include_peak_gpu_mem=(
                    torch.device(args.device).type == "cuda"
                ),
                ignore_oom=True,
                fancy_print=False,
            )
            points = swept.get(model_name)
            if not isinstance(points, list):
                points = []
            hit_oom_boundary = (
                max_batch == "OutOfMem"
                or (
                    isinstance(max_batch, int)
                    and not isinstance(max_batch, bool)
                    and max_batch < args.max_batch_size
                )
            )
            results.append(
                {
                    "model": model_name,
                    "family": family,
                    "model_source": source,
                    "device": args.device,
                    "precision": "fp32",
                    "max_batch_size": max_batch,
                    "max_batch_cap": args.max_batch_size,
                    "hit_oom_boundary": bool(hit_oom_boundary),
                    "batch_sizes": list(args.batch_sizes),
                    "points": points,
                }
            )
        except Exception as exc:
            logging.warning(
                "Scaling failed for model '%s': %s: %s",
                model_name,
                type(exc).__name__,
                exc,
            )
            results.append(
                {
                    "model": model_name,
                    "device": args.device,
                    "precision": "fp32",
                    "error": f"{type(exc).__name__}: {exc}",
                    "points": [],
                }
            )
        finally:
            model = None
            gc.collect()
            if torch.device(args.device).type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
        # Checkpoint after every model so --resume survives an interruption.
        _atomic_write_json(results_path, build_payload())
    _atomic_write_json(results_path, build_payload())
    print(f"Wrote {len(results)} scaling entries to {results_path}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())

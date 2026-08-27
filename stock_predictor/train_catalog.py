"""Resumable command-line training for the local NSE stock catalog."""

from __future__ import annotations

import argparse
import logging

from app.config import NIFTY_50_SYMBOLS, NSE_STOCK_CATALOG, SETTINGS
from app.main import build_prediction_service
from app.utils import configure_logging


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse batch-training command-line options."""
    parser = argparse.ArgumentParser(
        description=(
            "Train missing stock models sequentially. Existing artifacts are "
            "skipped unless --force is supplied."
        )
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Train at most this many stocks during the current run.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Retrain stocks that already have model artifacts.",
    )
    parser.add_argument(
        "--universe",
        choices=("catalog", "nifty50"),
        default="catalog",
        help="Choose the local catalog or current NIFTY 50 constituents.",
    )
    return parser.parse_args()


def main() -> None:
    """Train catalog stocks sequentially so interrupted runs can resume."""
    args = parse_args()
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be at least 1.")

    configure_logging()
    SETTINGS.prepare_directories()
    service = build_prediction_service()
    catalog_names = dict(NSE_STOCK_CATALOG)
    selected = (
        [(symbol, catalog_names[symbol]) for symbol in NIFTY_50_SYMBOLS]
        if args.universe == "nifty50"
        else list(NSE_STOCK_CATALOG)
    )
    trained = 0
    skipped = 0
    failed = 0

    for symbol, name in selected:
        if args.limit is not None and trained >= args.limit:
            break
        if service.trainer.is_artifact_current(symbol) and not args.force:
            skipped += 1
            print(f"SKIP  {symbol:<16} {name}")
            continue

        print(f"TRAIN {symbol:<16} {name}")
        try:
            result = service.train(symbol)
            trained += 1
            print(
                f"DONE  {symbol:<16} {result.selected_model} "
                f"({result.training_rows + result.test_rows} rows)"
            )
        except Exception as exc:
            failed += 1
            LOGGER.exception("Batch training failed for %s", symbol)
            print(f"FAIL  {symbol:<16} {exc}")

    print(
        f"\nFinished: {trained} trained, {skipped} skipped, "
        f"{failed} failed."
    )


if __name__ == "__main__":
    main()

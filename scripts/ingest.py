"""
Standalone CLI for the ingestion pipeline.

Usage:
    python scripts/ingest.py           # skip if the collection already has data
    python scripts/ingest.py --force   # ingest even if it does
"""

import argparse
import logging
import sys
from pathlib import Path

# Make the `app` package importable when run as `python scripts/ingest.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Index USCIS pages into Qdrant.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="ingest even if the collection already has data",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    # Imported here so --help works without loading the embedding libraries
    from app.ingestion.pipeline import run_ingestion_pipeline

    print(run_ingestion_pipeline(force=args.force)["message"])


if __name__ == "__main__":
    main()

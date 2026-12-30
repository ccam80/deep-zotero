"""CLI entry point for indexing Zotero libraries."""
import argparse
import logging
import sys

from .config import Config
from .indexer import Indexer
from .zotero_api import ZoteroUnavailableError


def _update_visuals(indexer: Indexer, args: argparse.Namespace) -> int:
    """Update the selected papers' figures and tables, print a summary and return the exit code."""
    try:
        results = indexer.update_visuals(
            limit=args.limit, item_key=args.item_key, title_pattern=args.title,
        )
    except (ZoteroUnavailableError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    updated = [r for r in results if r.status == "indexed"]
    others = [r for r in results if r.status != "indexed"]
    print("\nUpdate complete:")
    print(f"  Papers updated: {len(updated)}")
    print(f"  Figures:        {sum(r.n_figures for r in updated)}")
    print(f"  Tables:         {sum(r.n_tables for r in updated)}")
    print(f"  Not updated:    {len(others)}")
    for r in others:
        print(f"    {r.item_key}: {r.reason}")
    return 1 if any(r.status == "failed" for r in results) else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="deep-zotero-index",
        description="Index Zotero PDFs into the chunk-RAG vector store.",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Force re-index all matching items (delete and rebuild)",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Maximum number of items to index",
    )
    parser.add_argument(
        "--item-key", type=str, nargs="+", default=None, metavar="KEY",
        help="Index only the items with these Zotero keys",
    )
    parser.add_argument(
        "--title", type=str, default=None,
        help="Regex pattern to filter items by title (case-insensitive)",
    )
    parser.add_argument(
        "--no-vision", action="store_true",
        help="Index text only, without figures and tables",
    )
    parser.add_argument(
        "--update-visuals", action="store_true",
        help="Extract figures and tables again for indexed papers that need it, "
             "and keep their text, instead of indexing",
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to config JSON file (default: $DEEP_ZOTERO_CONFIG, else config.json in the repo root)",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="Enable debug logging",
    )

    args = parser.parse_args(argv)
    if args.update_visuals and (args.force or args.no_vision):
        parser.error("--update-visuals cannot be combined with --force or --no-vision")

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )

    config = Config.load(args.config)
    errors = config.validate()
    if errors:
        for e in errors:
            print(f"Config error: {e}", file=sys.stderr)
        return 1

    if args.no_vision:
        config.vision_enabled = False

    indexer = Indexer(config)
    if args.update_visuals:
        return _update_visuals(indexer, args)
    try:
        result = indexer.index_all(
            force_reindex=args.force,
            limit=args.limit,
            item_key=args.item_key,
            title_pattern=args.title,
        )
    except ZoteroUnavailableError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    # Print summary
    print(f"\nIndexing complete:")
    if result["message"]:
        print(f"  {result['message']}")
    print(f"  Indexed:         {result['indexed']}")
    print(f"  Already indexed: {result['already_indexed']}")
    print(f"  Details updated: {result['metadata_updated']}")
    print(f"  Removed:         {result['removed']}")
    print(f"  Skipped (empty): {result['skipped']}")
    print(f"  Failed:          {result['failed']}")
    print(f"  Empty:           {result['empty']}")

    if result.get("quality_distribution"):
        dist = result["quality_distribution"]
        print(f"  Quality: A={dist.get('A',0)} B={dist.get('B',0)} "
              f"C={dist.get('C',0)} D={dist.get('D',0)} F={dist.get('F',0)}")

    if result.get("extraction_stats"):
        stats = result["extraction_stats"]
        print(f"  Pages: {stats.get('total_pages',0)} total, "
              f"{stats.get('text_pages',0)} text, "
              f"{stats.get('ocr_pages',0)} OCR, "
              f"{stats.get('empty_pages',0)} empty")

    # Print failures
    failures = [r for r in result["results"] if r.status == "failed"]
    if failures:
        print(f"\nFailures:")
        for f in failures:
            print(f"  {f.item_key}: {f.reason}")

    return 1 if result["failed"] > 0 and result["indexed"] == 0 else 0


if __name__ == "__main__":
    sys.exit(main())

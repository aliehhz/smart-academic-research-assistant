"""Command-line entry point for the document Q&A assistant."""
from __future__ import annotations

import argparse
import os
import sys
from print_format import format_farsi
from router import RoutedAnswer, route_query_with_details
from summarizer import summarize_document


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Smart Academic Research Assistant Q&A and Summarization"
    )
    parser.add_argument(
        "query", 
        nargs="*", 
        help="Question or explicit request to summarize the document"
    )
    parser.add_argument(
        "--distance-threshold",
        type=float,
        default=float(os.environ.get("DISTANCE_THRESHOLD", "1.8")),
        help="Maximum retrieval distance considered relevant (default: 1.8)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=int(os.environ.get("TOP_K", "3")),
        help="Number of chunks to retrieve (default: 3)",
    )
    return parser


def answer_query_with_details(
    query: str,
    *,
    distance_threshold: float = 1.8,
    top_k: int = 3,
) -> RoutedAnswer:
    """Route a query and keep the detected intent and any RAG citations."""
    return route_query_with_details(
        query=query,
        summarize=summarize_document,
        distance_threshold=distance_threshold,
        top_k=top_k,
    )


def answer_query(query: str, *, distance_threshold: float = 1.8, top_k: int = 3) -> str:
    """Route a user query to document summarization, overview, or RAG answering."""
    return answer_query_with_details(
        query,
        distance_threshold=distance_threshold,
        top_k=top_k,
    ).text


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.distance_threshold < 0:
        print("--distance-threshold must be non-negative.", file=sys.stderr)
        return 1

    if args.top_k < 1:
        print("--top-k must be at least 1.", file=sys.stderr)
        return 1

    query = " ".join(args.query).strip()
    if not query:
        try:
            query = input("پرسش خود را وارد کنید: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nعملیات لغو شد.", file=sys.stderr)
            return 1

    if not query:
        print("هیچ پرسشی دریافت نشد.", file=sys.stderr)
        return 1

    result = answer_query(
        query, 
        distance_threshold=args.distance_threshold, 
        top_k=args.top_k
    )
    print(format_farsi(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

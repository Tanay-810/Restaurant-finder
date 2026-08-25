"""
Console entry point.

    python main.py                                   # sample JSON shortlist
    python main.py --source manual
    python main.py --source places_api --query "sushi" --lat 19.0760 --lng 72.8777
"""

import argparse

from dotenv import load_dotenv

load_dotenv()

import config
from debate import run_debate
from output import print_debate, print_shortlist
from router import SOURCES, get_shortlist


def parse_args():
    p = argparse.ArgumentParser(description="Run a multi-agent restaurant debate.")
    p.add_argument("--source", default="sample_json", choices=list(SOURCES.keys()))
    p.add_argument("--query", default="restaurants")
    p.add_argument("--lat", type=float, default=None)
    p.add_argument("--lng", type=float, default=None)
    p.add_argument("--radius", type=int, default=3000, help="metres")
    p.add_argument("--no-cache", action="store_true", help="force a fresh Places call")
    return p.parse_args()


def run():
    args = parse_args()

    print(f"Model: {config.MODEL}  ({config.BASE_URL})")

    shortlist = get_shortlist(
        args.source,
        query=args.query,
        lat=args.lat,
        lng=args.lng,
        radius_m=args.radius,
        use_cache=not args.no_cache,
    )

    if not shortlist:
        print("No restaurants found. Try a wider radius or a different query.")
        return

    print_shortlist(shortlist)
    result = run_debate(shortlist, progress=lambda m: print(f"\n>> {m}"))
    print_debate(result)


if __name__ == "__main__":
    run()
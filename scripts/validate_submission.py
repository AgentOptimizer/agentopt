#!/usr/bin/env python3
"""Validate, and optionally build, an AgentOpt results submission (formats 1.0 and 1.1).

    python scripts/validate_submission.py validate submission.json
    python scripts/validate_submission.py build results.json --name "My QA set" \\
        --num-questions 200 --out submission.json [--no-numerical-results] [--text-records records.json]

The validator uses only the standard library, so it can run in a client or a
backend without extra installs. ``schemas/submission.schema.json`` describes the
same structure for tools that read JSON Schema; the rules that a schema cannot
express cover cross-field consistency and secret scanning. A server must
re-run these checks and its own sanitising; client-side validation is a courtesy.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Keep the standalone validator usable without installing AgentOpt's runtime dependencies.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "agentopt"))
try:
    from submission_format import _combo_from_label, build, build_replay, validate
finally:
    sys.path.pop(0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    v = sub.add_parser("validate", help="check a submission file")
    v.add_argument("file", type=Path)
    replay = sub.add_parser("build-replay", help="convert a numbers-only archived matrix replay")
    replay.add_argument("file", type=Path)
    replay.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("build", help="convert results.json into a submission file")
    b.add_argument("results", type=Path)
    b.add_argument("--name", required=True)
    b.add_argument("--num-questions", type=int, required=True)
    b.add_argument("--description")
    b.add_argument("--metric")
    b.add_argument("--no-numerical-results", action="store_true", help="user declined sharing numerical results")
    b.add_argument("--text-records", type=Path, help="JSON list of questions and responses; omit if the user declined")
    b.add_argument("--no-datapoints", action="store_true", help="leave out the per-question breakdown")
    b.add_argument("--out", type=Path, default=Path("submission.json"))
    args = parser.parse_args(argv)

    if args.command == "validate":
        doc = json.loads(args.file.read_text(encoding="utf-8"))
    elif args.command == "build-replay":
        doc = build_replay(json.loads(args.file.read_text(encoding="utf-8")))
    else:
        if args.no_numerical_results and args.text_records is None:
            print("Both sharing options are off. No submission written.")
            return 0
        text = json.loads(args.text_records.read_text(encoding="utf-8")) if args.text_records else None
        doc = build(json.loads(args.results.read_text(encoding="utf-8")), name=args.name,
                    num_questions=args.num_questions, description=args.description, metric=args.metric,
                    share_numbers=not args.no_numerical_results, text_records=text,
                    include_datapoints=not args.no_datapoints)
    problems = validate(doc)
    if problems:
        print(f"{len(problems)} problem(s):", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1
    if args.command in ("build", "build-replay"):
        args.out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.out}")
    else:
        print("Valid")
    return 0


if __name__ == "__main__":
    sys.exit(main())

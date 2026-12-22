"""Execute regression checks against a trusted local Python provider."""

import json
import sys
from argparse import ArgumentParser
from importlib import import_module

from searchfix.fix.workspace import Workspace


def main(argv=None):
    p = ArgumentParser(prog="searchfix")
    p.add_argument("command", choices=["test", "audit", "log", "diff"])
    p.add_argument("path")
    p.add_argument(
        "--provider",
        help="Trusted installed module:callable returning ordered records or Batch",
    )
    p.add_argument("--draft", action="store_true", help="Test uncommitted rules")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    try:
        provider = None
        if args.command != "log":
            if not args.provider:
                p.error("Supply --provider module:function")
            module, func = args.provider.split(":", 1)
            provider = getattr(import_module(module), func)
            if not callable(provider):
                raise TypeError("Provider is not callable")
        app = Workspace.load(args.path, provider or (lambda _: []))
        status = 0
        if args.command == "test":
            report = app.test(revision=None if args.draft else "HEAD")
            rows = report.rows
            status = 0 if rows and report.ok else 1
        elif args.command == "audit":
            rows = app.audit()
        elif args.command == "log":
            rows = [
                dict(id=r.id, message=r.message, parent=r.parent, timestamp=r.timestamp)
                for r in app.history()
            ]
        else:
            rows = [dict(query=d.query, moves=d.moves) for d in app.diff()]
        if args.json:
            print(json.dumps(rows, ensure_ascii=False))
        else:
            for row in rows:
                print("  ".join(f"{k}={v}" for k, v in row.items() if v is not None))
            print(f"{len(rows)} entries")
        return status
    except Exception as exc:
        print(f"searchfix: {exc}", file=sys.stderr)
        return 2

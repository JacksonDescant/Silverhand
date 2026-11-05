"""Inspect and control local memory: uv run python -m server.memory.cli --help."""
import argparse
import json
from pathlib import Path

from .store import MemoryStore


def main(argv=None):
    parser = argparse.ArgumentParser(description="Inspect and manage Silverhand's local memory.")
    parser.add_argument("--db", type=Path, help="Database path; defaults to memory.companion_db in server/config.yaml")
    parser.add_argument("--user", help="Profile id; defaults to memory.user_id")
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list"); listing.add_argument("kind", choices=("facts", "episodes"), nargs="?", default="facts")
    search = sub.add_parser("search"); search.add_argument("query")
    show = sub.add_parser("show"); show.add_argument("kind", choices=("facts", "episodes")); show.add_argument("id", type=int)
    delete = sub.add_parser("delete"); delete.add_argument("kind", choices=("facts", "episodes")); delete.add_argument("id", type=int)
    sub.add_parser("export")
    wipe = sub.add_parser("wipe"); wipe.add_argument("--yes", action="store_true", help="Confirm deletion for this profile")
    args = parser.parse_args(argv)
    if args.db is None or args.user is None:
        from server.config import load_config, repo_path
        cfg = load_config()["memory"]
        path, user = args.db or repo_path(cfg["companion_db"]), args.user or cfg.get("user_id", "local-user")
    else:
        path, user = args.db, args.user
    store = MemoryStore(path, user)
    if args.command == "list": result = store.list(args.kind)
    elif args.command == "search": result = store.search(args.query)
    elif args.command == "show": result = next((row for row in store.list(args.kind) if row["id"] == args.id), None)
    elif args.command == "delete": result = {"deleted": store.delete(args.kind, args.id)}
    elif args.command == "export": result = store.export()
    else:
        if not args.yes:
            parser.error("wipe requires --yes; this deletes the selected profile's persistent memory")
        result = {"deleted_source_records": store.forget("*")}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
"""``sinter-vault`` CLI for managing multi-user per-user encrypted Sinter vaults."""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from .store import StoredLesson
from .vault import MultiUserVaultManager


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sinter-vault",
        description="Manage multi-user per-user encrypted Sinter vaults.",
    )
    p.add_argument("--vault-dir", required=True, help="Root vault directory")
    sub = p.add_subparsers(dest="cmd", required=True)

    c_create = sub.add_parser("create-user", help="Create a new user vault and print its one-time Bearer token")
    c_create.add_argument("user_id")
    c_create.add_argument("--display-name", default="")
    c_create.add_argument("--admin", action="store_true")
    c_create.add_argument("--no-encrypt", action="store_true")

    sub.add_parser("list-users", help="List users (sanitized: zero hashes/keys)")

    c_dis = sub.add_parser("disable-user", help="Disable a user vault")
    c_dis.add_argument("user_id")

    c_en = sub.add_parser("enable-user", help="Re-enable a disabled user vault")
    c_en.add_argument("user_id")

    c_rot = sub.add_parser("rotate-token", help="Rotate Bearer token and re-encrypt DB + snapshots")
    c_rot.add_argument("user_id")
    c_rot.add_argument("--old-token", required=True)

    c_sh = sub.add_parser("add-shared", help="Add a shared read-only lesson visible to all users")
    c_sh.add_argument("--id", required=True, dest="lesson_id")
    c_sh.add_argument("--rule", required=True)
    c_sh.add_argument("--type", dest="memory_type", choices=("behavior", "exact_fact", "skill"), default="behavior")
    c_sh.add_argument("--project", default="global")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    mgr = MultiUserVaultManager(args.vault_dir)
    try:
        if args.cmd == "create-user":
            rec, tok = mgr.create_user(
                args.user_id,
                display_name=args.display_name,
                role=("admin" if args.admin else "user"),
                encrypted=not args.no_encrypt,
            )
            print(json.dumps({"user": rec.to_public_dict(), "token": tok}, indent=2))
        elif args.cmd == "list-users":
            print(json.dumps({"users": mgr.list_users()}, indent=2))
        elif args.cmd == "disable-user":
            mgr.disable_user(args.user_id)
            print(json.dumps({"user_id": args.user_id, "disabled": True}, indent=2))
        elif args.cmd == "enable-user":
            mgr.enable_user(args.user_id)
            print(json.dumps({"user_id": args.user_id, "disabled": False}, indent=2))
        elif args.cmd == "rotate-token":
            new_tok = mgr.rotate_token(args.user_id, args.old_token)
            print(json.dumps({"user_id": args.user_id, "token": new_tok}, indent=2))
        elif args.cmd == "add-shared":
            shared = mgr.get_shared_store()
            assert shared is not None
            ls = StoredLesson(
                lesson_id=args.lesson_id,
                rule=args.rule,
                memory_type=args.memory_type,
                project_id=args.project,
            )
            shared.put(ls)
            print(json.dumps({"shared": ls.to_dict()}, indent=2))
    finally:
        mgr.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Minimal entrypoint: run the Cloud Run HTTP service or the one-time local Google OAuth bootstrap."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import load_config, resolve_identity
from .connectors import GoogleGmailConnector, GoogleOAuthClient
from .memory import MemoryBank
from .server import serve


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m apt_hunter",
        description="apt_hunter email-driven Cloud Run service and one-time Google OAuth bootstrap.",
    )
    parser.add_argument("--root", type=Path, default=None, help="Workspace root directory")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("serve", help="Start the Cloud Run HTTP service (default)")

    p_auth = sub.add_parser("auth", help="Run one-time Google OAuth2 PKCE bootstrap for the dedicated agent mailbox")
    p_auth.add_argument("--manual", action="store_true", help="Paste redirected localhost URL (for remote SSH/Cloudtop)")

    args = parser.parse_args(argv)
    cfg = load_config(root_dir=args.root)

    if args.command == "auth":
        oauth = GoogleOAuthClient(cfg.credentials_path, cfg.token_path)
        oauth.authorize(manual=bool(args.manual))
        print(f"Authorization complete. Token saved to {cfg.token_path} (mode 0600).")

        # Verify which Gmail account was authenticated and auto-populate agent.email in profile.yaml if unset.
        memory = MemoryBank(cfg.memory_dir)
        profile = memory.load_profile()
        ident = resolve_identity(cfg, profile)
        try:
            authed_email = GoogleGmailConnector(oauth).get_authenticated_email()
        except Exception as exc:
            authed_email = ""
            print(f"Note: could not query Gmail profile to verify address ({exc}).")

        if authed_email:
            print(f"Authenticated Gmail account: {authed_email}")
            if ident.owner_email and authed_email == ident.owner_email:
                print(
                    "WARNING: Authenticated account matches applicant.email (your personal email). "
                    "Re-run `python3 -m apt_hunter auth` signed into your dedicated agent Gmail account "
                    "for full mailbox separation."
                )
            else:
                agent_sec = profile.setdefault("agent", {})
                if not agent_sec.get("email"):
                    agent_sec["email"] = authed_email
                    memory.save_profile(profile)
                    print(f"Saved agent.email = {authed_email} in {memory.profile_path}.")
                elif str(agent_sec.get("email")).strip().lower() != authed_email:
                    print(
                        f"WARNING: memory/profile.yaml agent.email is '{agent_sec.get('email')}', "
                        f"but authenticated account is '{authed_email}'."
                    )
        print("Next: share your personal Google Calendar (read-only free/busy) with the agent account,")
        print("then deploy to Cloud Run with `./deploy/deploy_cloud_run.sh`.")
        return 0

    return serve(cfg)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

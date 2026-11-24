"""
GitHub PR comment: post or update ONE DocSync comment per pull request.
Input: RunResult, PR number, repository (owner/name) and GITHUB_TOKEN (from the Actions environment).
Output: dict with status created/updated/dry_run. The comment carries a hidden marker so later runs update it
instead of adding a new one; all PR comments are paged through so the marker is found on busy PRs.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any

from docsync.models import RunResult
from docsync.report.markdown_report import generate_markdown_report

DOCSYNC_COMMENT_MARKER = "<!-- docsync-comment -->"
API = "https://api.github.com"
TIMEOUT_S = 20


def github_request(method: str, url: str, token: str, payload: dict | None = None) -> Any:
    """Small JSON helper over urllib with auth, a timeout and readable errors."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "docsync-ci",
        "Content-Type": "application/json",
    })
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        body = resp.read().decode("utf-8")
        return json.loads(body) if body else None


def find_existing_comment(repo: str, pr_number: int, token: str) -> int | None:
    page = 1
    while page <= 20:  # 2 000 comments is far beyond any real PR
        url = f"{API}/repos/{repo}/issues/{pr_number}/comments?per_page=100&page={page}"
        comments = github_request("GET", url, token)
        for c in comments or []:
            if DOCSYNC_COMMENT_MARKER in (c.get("body") or ""):
                return c.get("id")
        if not comments or len(comments) < 100:
            return None
        page += 1
    return None


def post_or_update_pr_comment(result: RunResult, pr_number: int | None = None, repo: str | None = None,
                              token: str | None = None, dry_run: bool = False) -> dict[str, Any]:
    token = token or os.environ.get("GITHUB_TOKEN")
    repo = repo or os.environ.get("GITHUB_REPOSITORY")
    if not pr_number and os.environ.get("PR_NUMBER", "").isdigit():
        pr_number = int(os.environ["PR_NUMBER"])
    body = f"{DOCSYNC_COMMENT_MARKER}\n" + generate_markdown_report(result)

    if dry_run or not (token and repo and pr_number):
        sys.stdout.write("[DocSync] PR comment (dry run, not posted):\n" + body + "\n")
        return {"status": "dry_run", "body": body}

    try:
        existing = find_existing_comment(repo, pr_number, token)
        if existing:
            data = github_request("PATCH", f"{API}/repos/{repo}/issues/comments/{existing}", token, {"body": body})
            return {"status": "updated", "id": existing, "url": (data or {}).get("html_url")}
        data = github_request("POST", f"{API}/repos/{repo}/issues/{pr_number}/comments", token, {"body": body})
        return {"status": "created", "id": (data or {}).get("id"), "url": (data or {}).get("html_url")}
    except (urllib.error.URLError, TimeoutError) as exc:
        sys.stderr.write(f"[DocSync] Could not post the PR comment: {exc}\n")
        return {"status": "error", "error": str(exc)}

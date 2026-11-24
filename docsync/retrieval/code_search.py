"""
Code search providers: find where a changed symbol is called or mentioned.
Input: a query such as "fetch_data(" and a result limit.
Output: SearchHit list (file, line, snippet, source). LocalSearchProvider reads the repository once and
searches the in-memory copy; SourcegraphProvider calls a Sourcegraph instance's GraphQL API and falls back
to local search (recording that it did) when the instance is not configured or not reachable.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Protocol

import requests

from docsync.models import SearchHit

DEFAULT_EXCLUDES = ("venv/", ".venv/", ".git/", "site-packages/", "node_modules/", "build/", "dist/",
                    ".docsync_cache/", "__pycache__/")


class CodeSearchProvider(Protocol):
    def search(self, query: str, limit: int = 5) -> list[SearchHit]: ...


class LocalSearchProvider:
    """Literal search over the repository's .py files, indexed once per provider instance."""

    def __init__(self, repo_path: str, exclude: tuple[str, ...] = DEFAULT_EXCLUDES,
                 include_tests: bool = False, files: dict[str, str] | None = None) -> None:
        self.repo_path = Path(repo_path)
        self.exclude = exclude + (() if include_tests else ("tests/", "test/"))
        self._files: list[tuple[str, list[str]]] | None = None
        if files is not None:  # files already read (e.g. as committed at the head SHA)
            self._files = [(rel, text.splitlines()) for rel, text in sorted(files.items())
                           if not any(rel.startswith(x) or f"/{x}" in f"/{rel}" for x in self.exclude)]

    def _index(self) -> list[tuple[str, list[str]]]:
        if self._files is None:
            self._files = []
            if self.repo_path.is_dir():
                for path in sorted(self.repo_path.rglob("*.py")):
                    rel = path.relative_to(self.repo_path).as_posix()
                    if any(rel.startswith(x) or f"/{x}" in f"/{rel}" for x in self.exclude):
                        continue
                    try:
                        self._files.append((rel, path.read_text(encoding="utf-8", errors="replace").splitlines()))
                    except OSError:
                        continue
        return self._files

    def search(self, query: str, limit: int = 5) -> list[SearchHit]:
        needle = query.strip()
        if not needle:
            return []
        name = needle.rstrip("(").split(".")[-1]
        definition = re.compile(rf"^\s*(?:async\s+)?(?:def|class)\s+{re.escape(name)}\b")
        hits: list[SearchHit] = []
        for rel, lines in self._index():
            for i, line in enumerate(lines, start=1):
                stripped = line.strip()
                if needle in line and not definition.match(line) and not stripped.startswith("#"):
                    hits.append(SearchHit(file=rel, line=i, snippet=stripped[:160], source="local", score=1.0))
                    if len(hits) >= limit:
                        return hits
        return hits


_GQL = """
query DocSyncSearch($query: String!) {
  search(query: $query, version: V3, patternType: literal) {
    results { results { ... on FileMatch { file { path } lineMatches { lineNumber preview } } } }
  }
}
"""


class SourcegraphProvider:
    """Sourcegraph GraphQL search with an explicit, recorded local fallback."""

    def __init__(self, url: str, token: str, local_fallback: LocalSearchProvider, repo: str = "",
                 timeout_s: float = 5.0) -> None:
        self.url = (url or "").rstrip("/")
        self.token = token or ""
        self.repo = repo
        self.local_fallback = local_fallback
        self.timeout_s = timeout_s
        self.sourcegraph_used = False
        self.last_error = ""
        self.latencies: list[float] = []

    def is_configured(self) -> bool:
        return bool(self.url and self.token)

    def build_query(self, query: str, limit: int) -> str:
        repo_filter = f"repo:^{re.escape(self.repo)}$ " if self.repo else ""
        return f"{repo_filter}lang:python type:file count:{limit} {query}"

    def search(self, query: str, limit: int = 5) -> list[SearchHit]:
        if not self.is_configured():
            return self.local_fallback.search(query, limit)
        start = time.perf_counter()
        try:
            resp = requests.post(
                f"{self.url}/.api/graphql",
                json={"query": _GQL, "variables": {"query": self.build_query(query, limit)}},
                headers={"Authorization": f"token {self.token}"},
                timeout=self.timeout_s,
            )
            if resp.status_code != 200:
                raise ValueError(f"HTTP {resp.status_code}")
            data = resp.json()
            if data.get("errors"):
                raise ValueError(str(data["errors"])[:200])
        except (requests.RequestException, ValueError, TypeError) as exc:
            self.last_error = str(exc)[:200]
            return self.local_fallback.search(query, limit)
        finally:
            self.latencies.append(round(time.perf_counter() - start, 3))

        hits: list[SearchHit] = []
        matches = (((data.get("data") or {}).get("search") or {}).get("results") or {}).get("results") or []
        for match in matches:
            path = (match.get("file") or {}).get("path", "")
            for lm in match.get("lineMatches") or []:
                # Sourcegraph LineMatch.lineNumber is 0-based; DocSync uses 1-based lines everywhere
                hits.append(SearchHit(file=path, line=int(lm.get("lineNumber", 0)) + 1,
                                      snippet=(lm.get("preview") or "").strip()[:160], source="sourcegraph", score=1.0))
                if len(hits) >= limit:
                    break
            if len(hits) >= limit:
                break
        # A reachable instance that answered counts as used, even when it found nothing
        self.sourcegraph_used = True
        return hits

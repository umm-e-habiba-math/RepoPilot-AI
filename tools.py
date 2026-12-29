"""CrewAI tools wrapping GitHub REST API calls with live execution telemetry."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from github_client import (
    GitHubClientError,
    fetch_repository_info,
    fetch_repository_languages,
    fetch_repository_readme,
)


class RepoToolInput(BaseModel):
    """Input schema accepting a GitHub repository URL or owner/repo identifier."""

    repo_url: str = Field(
        ...,
        description="Public GitHub repository URL (e.g., https://github.com/owner/repo) or owner/repo.",
    )


class _TrackedGitHubTool(BaseTool):
    """Base tool supporting cached data lookup and real execution telemetry recording."""

    cache_lookup: Optional[Callable[[str, str], Optional[dict[str, Any]]]] = Field(
        default=None, exclude=True
    )
    cache_store: Optional[Callable[[str, str, dict[str, Any]], None]] = Field(
        default=None, exclude=True
    )
    activity_sink: Optional[Callable[[dict[str, Any]], None]] = Field(
        default=None, exclude=True
    )

    def _record_activity(
        self,
        status: str,
        duration_ms: float,
        repo_url: str,
        cached: bool = False,
        detail: str = "",
    ) -> None:
        if self.activity_sink is None:
            return
        entry = {
            "tool_name": self.name,
            "status": status,
            "duration_ms": round(duration_ms, 2),
            "repo_url": repo_url,
            "cached": cached,
            "detail": detail,
            "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
        }
        self.activity_sink(entry)


class RepositoryInfoTool(_TrackedGitHubTool):
    """Tool 1: Fetches repository metadata from the GitHub REST API."""

    name: str = "Repository Info Tool"
    description: str = (
        "Fetches public GitHub repository metadata including name, owner, description, "
        "stars, forks, and open issues count (noting that GitHub's open issue count includes pull requests)."
    )
    args_schema: type[BaseModel] = RepoToolInput

    def _run(self, repo_url: str) -> str:
        start = time.perf_counter()
        cache_key = "repo_info"
        try:
            if self.cache_lookup:
                cached_val = self.cache_lookup(cache_key, repo_url)
                if cached_val is not None:
                    elapsed = (time.perf_counter() - start) * 1000.0
                    self._record_activity(
                        status="Success (Cached)",
                        duration_ms=elapsed,
                        repo_url=repo_url,
                        cached=True,
                        detail=cached_val.get("full_name", repo_url),
                    )
                    return json.dumps(cached_val, ensure_ascii=False)

            result = fetch_repository_info(repo_url)
            if self.cache_store:
                self.cache_store(cache_key, repo_url, result)
            elapsed = (time.perf_counter() - start) * 1000.0
            self._record_activity(
                status="Success",
                duration_ms=elapsed,
                repo_url=repo_url,
                cached=False,
                detail=result.get("full_name", repo_url),
            )
            return json.dumps(result, ensure_ascii=False)
        except GitHubClientError as exc:
            elapsed = (time.perf_counter() - start) * 1000.0
            self._record_activity(
                status="Error",
                duration_ms=elapsed,
                repo_url=repo_url,
                cached=False,
                detail=str(exc),
            )
            return json.dumps({"error": str(exc)}, ensure_ascii=False)
        except Exception:
            elapsed = (time.perf_counter() - start) * 1000.0
            self._record_activity(
                status="Error",
                duration_ms=elapsed,
                repo_url=repo_url,
                cached=False,
                detail="Unexpected failure while retrieving repository metadata.",
            )
            return json.dumps(
                {"error": "Unexpected failure while retrieving repository metadata."},
                ensure_ascii=False,
            )


class LanguageAnalyzerTool(_TrackedGitHubTool):
    """Tool 2: Retrieves repository programming languages in bytes and percentages."""

    name: str = "Language Analyzer Tool"
    description: str = (
        "Retrieves programming languages used in a public GitHub repository along with "
        "exact byte counts and percentage shares."
    )
    args_schema: type[BaseModel] = RepoToolInput

    def _run(self, repo_url: str) -> str:
        start = time.perf_counter()
        cache_key = "languages"
        try:
            if self.cache_lookup:
                cached_val = self.cache_lookup(cache_key, repo_url)
                if cached_val is not None:
                    elapsed = (time.perf_counter() - start) * 1000.0
                    self._record_activity(
                        status="Success (Cached)",
                        duration_ms=elapsed,
                        repo_url=repo_url,
                        cached=True,
                        detail=f"{len(cached_val.get('languages', []))} languages",
                    )
                    return json.dumps(cached_val, ensure_ascii=False)

            result = fetch_repository_languages(repo_url)
            if self.cache_store:
                self.cache_store(cache_key, repo_url, result)
            elapsed = (time.perf_counter() - start) * 1000.0
            self._record_activity(
                status="Success",
                duration_ms=elapsed,
                repo_url=repo_url,
                cached=False,
                detail=f"{len(result.get('languages', []))} languages",
            )
            return json.dumps(result, ensure_ascii=False)
        except GitHubClientError as exc:
            elapsed = (time.perf_counter() - start) * 1000.0
            self._record_activity(
                status="Error",
                duration_ms=elapsed,
                repo_url=repo_url,
                cached=False,
                detail=str(exc),
            )
            return json.dumps({"error": str(exc)}, ensure_ascii=False)
        except Exception:
            elapsed = (time.perf_counter() - start) * 1000.0
            self._record_activity(
                status="Error",
                duration_ms=elapsed,
                repo_url=repo_url,
                cached=False,
                detail="Unexpected failure while analyzing languages.",
            )
            return json.dumps(
                {"error": "Unexpected failure while analyzing languages."},
                ensure_ascii=False,
            )


class ReadmeReaderTool(_TrackedGitHubTool):
    """Tool 3: Fetches, decodes, and safely truncates repository README content."""

    name: str = "README Reader Tool"
    description: str = (
        "Fetches and decodes the repository README documentation (safely truncated if very long) "
        "so it can be summarized as untrusted repository data."
    )
    args_schema: type[BaseModel] = RepoToolInput

    def _run(self, repo_url: str) -> str:
        start = time.perf_counter()
        cache_key = "readme"
        try:
            if self.cache_lookup:
                cached_val = self.cache_lookup(cache_key, repo_url)
                if cached_val is not None:
                    elapsed = (time.perf_counter() - start) * 1000.0
                    self._record_activity(
                        status="Success (Cached)",
                        duration_ms=elapsed,
                        repo_url=repo_url,
                        cached=True,
                        detail=cached_val.get("message", "README cached"),
                    )
                    return json.dumps(cached_val, ensure_ascii=False)

            result = fetch_repository_readme(repo_url)
            if self.cache_store:
                self.cache_store(cache_key, repo_url, result)
            elapsed = (time.perf_counter() - start) * 1000.0
            self._record_activity(
                status="Success",
                duration_ms=elapsed,
                repo_url=repo_url,
                cached=False,
                detail=result.get("message", "README fetched"),
            )
            return json.dumps(result, ensure_ascii=False)
        except GitHubClientError as exc:
            elapsed = (time.perf_counter() - start) * 1000.0
            self._record_activity(
                status="Error",
                duration_ms=elapsed,
                repo_url=repo_url,
                cached=False,
                detail=str(exc),
            )
            return json.dumps({"error": str(exc)}, ensure_ascii=False)
        except Exception:
            elapsed = (time.perf_counter() - start) * 1000.0
            self._record_activity(
                status="Error",
                duration_ms=elapsed,
                repo_url=repo_url,
                cached=False,
                detail="Unexpected failure while reading README.",
            )
            return json.dumps(
                {"error": "Unexpected failure while reading README."},
                ensure_ascii=False,
            )


def build_repository_tools(
    cache_lookup: Optional[Callable[[str, str], Optional[dict[str, Any]]]] = None,
    cache_store: Optional[Callable[[str, str, dict[str, Any]], None]] = None,
    activity_sink: Optional[Callable[[dict[str, Any]], None]] = None,
) -> list[_TrackedGitHubTool]:
    """Instantiate the three CrewAI tools with optional cache and activity hooks."""
    return [
        RepositoryInfoTool(
            cache_lookup=cache_lookup,
            cache_store=cache_store,
            activity_sink=activity_sink,
        ),
        LanguageAnalyzerTool(
            cache_lookup=cache_lookup,
            cache_store=cache_store,
            activity_sink=activity_sink,
        ),
        ReadmeReaderTool(
            cache_lookup=cache_lookup,
            cache_store=cache_store,
            activity_sink=activity_sink,
        ),
    ]

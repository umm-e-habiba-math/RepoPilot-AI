"""GitHub public REST API client with URL parsing, safe decoding, and rate-limit handling."""

from __future__ import annotations

import base64
import re
from typing import Any, Callable
from urllib.parse import urlparse

import requests

GITHUB_API_BASE = "https://api.github.com"
DEFAULT_TIMEOUT = 15
MAX_README_CHARS = 12000


class GitHubClientError(Exception):
    """Domain exception for GitHub REST API and repository validation failures."""


def parse_repo_url(repo_url: str) -> tuple[str, str]:
    """Validate and extract (owner, repo) from a GitHub repository URL or owner/repo slug."""
    if not repo_url or not isinstance(repo_url, str):
        raise GitHubClientError("Please provide a valid GitHub repository URL.")

    cleaned = repo_url.strip()
    if cleaned.endswith(".git"):
        cleaned = cleaned[:-4]
    cleaned = cleaned.rstrip("/")

    if re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", cleaned):
        owner, repo = cleaned.split("/", 1)
        return owner, repo

    if not re.match(r"^https?://", cleaned, flags=re.IGNORECASE):
        cleaned = f"https://{cleaned}"

    parsed = urlparse(cleaned)
    host = (parsed.netloc or "").lower()
    if host not in {"github.com", "www.github.com"}:
        raise GitHubClientError(
            "Invalid URL: only public github.com repository URLs are supported."
        )

    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) < 2:
        raise GitHubClientError(
            "Invalid GitHub repository URL. Expected format: https://github.com/owner/repo"
        )

    owner, repo = parts[0], parts[1]
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", owner) or not re.fullmatch(
        r"[A-Za-z0-9_.-]+", repo
    ):
        raise GitHubClientError("Repository owner or name contains invalid characters.")

    return owner, repo


def _request_json(
    endpoint: str,
    http_get: Callable[..., Any] = requests.get,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Perform an unauthenticated GET request against the GitHub REST API."""
    url = f"{GITHUB_API_BASE}{endpoint}"
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "RepoPilot-AI-Analyst/1.0",
    }
    try:
        response = http_get(url, headers=headers, timeout=timeout)
    except requests.Timeout as exc:
        raise GitHubClientError(
            "GitHub API request timed out. Please try again shortly."
        ) from exc
    except requests.RequestException as exc:
        raise GitHubClientError(
            "Network error while contacting the GitHub REST API."
        ) from exc

    status = getattr(response, "status_code", 0)
    if status == 404:
        raise GitHubClientError(
            "Repository or resource was not found on GitHub (404). Ensure the repository exists and is public."
        )
    if status in (403, 429):
        remaining = response.headers.get("X-RateLimit-Remaining")
        reset_ts = response.headers.get("X-RateLimit-Reset")
        if remaining == "0" or status == 429:
            reset_hint = f" (resets at Unix timestamp {reset_ts})" if reset_ts else ""
            raise GitHubClientError(
                f"GitHub unauthenticated API rate limit reached{reset_hint}. Please wait and retry."
            )
        raise GitHubClientError(
            "GitHub API access forbidden (403). The repository may be private or restricted."
        )
    if status >= 400:
        raise GitHubClientError(f"GitHub API returned unexpected HTTP {status}.")

    try:
        data = response.json()
    except ValueError as exc:
        raise GitHubClientError("Failed to parse JSON response from GitHub API.") from exc

    if not isinstance(data, dict):
        raise GitHubClientError("Unexpected response structure from GitHub API.")
    return data


def fetch_repository_info(
    repo_url: str,
    http_get: Callable[..., Any] = requests.get,
) -> dict[str, Any]:
    """Fetch repository metadata: name, description, stars, forks, open issues, and owner."""
    owner, repo = parse_repo_url(repo_url)
    payload = _request_json(f"/repos/{owner}/{repo}", http_get=http_get)

    owner_info = payload.get("owner") or {}
    license_info = payload.get("license") or {}

    return {
        "full_name": payload.get("full_name") or f"{owner}/{repo}",
        "name": payload.get("name") or repo,
        "owner": owner_info.get("login") or owner,
        "owner_url": owner_info.get("html_url") or f"https://github.com/{owner}",
        "html_url": payload.get("html_url") or f"https://github.com/{owner}/{repo}",
        "description": payload.get("description") or "No description provided.",
        "stars": int(payload.get("stargazers_count", 0)),
        "forks": int(payload.get("forks_count", 0)),
        "open_issues": int(payload.get("open_issues_count", 0)),
        "open_issues_note": "GitHub's open_issues_count includes both open issues and open pull requests.",
        "default_branch": payload.get("default_branch") or "main",
        "primary_language": payload.get("language") or "Not specified",
        "license": license_info.get("spdx_id") or license_info.get("name") or "None",
        "topics": payload.get("topics") or [],
        "updated_at": payload.get("updated_at") or "",
        "created_at": payload.get("created_at") or "",
    }


def fetch_repository_languages(
    repo_url: str,
    http_get: Callable[..., Any] = requests.get,
) -> dict[str, Any]:
    """Fetch programming languages and calculate byte counts and percentage breakdown."""
    owner, repo = parse_repo_url(repo_url)
    raw_langs = _request_json(f"/repos/{owner}/{repo}/languages", http_get=http_get)

    clean_langs: dict[str, int] = {
        str(lang): int(byte_count)
        for lang, byte_count in raw_langs.items()
        if isinstance(byte_count, (int, float)) and byte_count > 0
    }
    total_bytes = sum(clean_langs.values())

    breakdown: list[dict[str, Any]] = []
    if total_bytes > 0:
        for lang, byte_count in sorted(
            clean_langs.items(), key=lambda item: item[1], reverse=True
        ):
            pct = round((byte_count / total_bytes) * 100.0, 2)
            breakdown.append(
                {
                    "language": lang,
                    "bytes": byte_count,
                    "percentage": pct,
                }
            )

    return {
        "full_name": f"{owner}/{repo}",
        "total_bytes": total_bytes,
        "languages": breakdown,
    }


def fetch_repository_readme(
    repo_url: str,
    max_chars: int = MAX_README_CHARS,
    http_get: Callable[..., Any] = requests.get,
) -> dict[str, Any]:
    """Fetch, base64-decode, and safely truncate the repository README."""
    owner, repo = parse_repo_url(repo_url)
    try:
        payload = _request_json(f"/repos/{owner}/{repo}/readme", http_get=http_get)
    except GitHubClientError as exc:
        if "(404)" in str(exc):
            return {
                "full_name": f"{owner}/{repo}",
                "found": False,
                "path": None,
                "content": "",
                "truncated": False,
                "original_length": 0,
                "message": "No README file was found in this repository.",
            }
        raise

    encoding = (payload.get("encoding") or "").lower()
    raw_content = payload.get("content") or ""
    if encoding == "base64":
        try:
            decoded_bytes = base64.b64decode(raw_content, validate=False)
            text = decoded_bytes.decode("utf-8", errors="replace")
        except Exception as exc:
            raise GitHubClientError("Failed to decode base64 README content.") from exc
    else:
        text = str(raw_content)

    original_length = len(text)
    truncated = original_length > max_chars
    safe_text = text[:max_chars] if truncated else text

    return {
        "full_name": f"{owner}/{repo}",
        "found": True,
        "path": payload.get("path") or "README.md",
        "content": safe_text,
        "truncated": truncated,
        "original_length": original_length,
        "message": (
            f"README loaded ({original_length} chars, truncated to {max_chars} chars)."
            if truncated
            else f"README loaded ({original_length} chars)."
        ),
    }

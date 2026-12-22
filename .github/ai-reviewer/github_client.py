"""Zero-dependency GitHub REST API v3 client for Pull Request reviews."""

from __future__ import annotations

import base64
import json
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class GitHubAPIError(RuntimeError):
    """Raised on GitHub REST API errors."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"GitHub API HTTP {status_code}: {message}")
        self.status_code = status_code
        self.body = message


class GitHubClient:
    """Lightweight GitHub REST API wrapper using stdlib urllib."""

    def __init__(
        self,
        token: str,
        repo: str,
        api_url: str = "https://api.github.com",
        timeout_seconds: int = 30,
    ) -> None:
        if "/" not in repo:
            raise ValueError(f"无效的仓库名称格式 (期望 owner/repo): {repo!r}")
        self.token = token
        self.repo = repo.strip("/")
        self.api_url = api_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        accept: str = "application/vnd.github+json",
    ) -> Any:
        url = f"{self.api_url}{path}" if path.startswith("/") else path
        data = (
            json.dumps(payload, ensure_ascii=False).encode("utf-8")
            if payload is not None
            else None
        )
        headers = {
            "Accept": accept,
            "Authorization": f"Bearer {self.token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "ai-pr-reviewer/2.0",
        }
        if data is not None:
            headers["Content-Type"] = "application/json"

        for attempt in range(1, 4):
            req = urllib.request.Request(url=url, data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                    return json.loads(raw) if raw.strip() else {}
            except urllib.error.HTTPError as exc:
                err_text = ""
                try:
                    err_text = exc.read().decode("utf-8", errors="replace")[:1000]
                except Exception:
                    pass
                if exc.code in RETRYABLE_STATUS and attempt < 3:
                    time.sleep(2**attempt)
                    continue
                raise GitHubAPIError(exc.code, err_text) from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt < 3:
                    time.sleep(2**attempt)
                    continue
                raise GitHubAPIError(0, f"网络连接失败: {exc}") from exc
        return {}

    def _paginate(self, path: str, max_pages: int = 20) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        sep = "&" if "?" in path else "?"
        for page in range(1, max_pages + 1):
            paged_path = f"{path}{sep}per_page=100&page={page}"
            batch = self._request("GET", paged_path)
            if not isinstance(batch, list) or not batch:
                break
            results.extend(batch)
            if len(batch) < 100:
                break
        return results

    def get_pull_request(self, pr_number: int) -> dict[str, Any]:
        return self._request("GET", f"/repos/{self.repo}/pulls/{pr_number}")

    def list_pull_request_files(self, pr_number: int) -> list[dict[str, Any]]:
        return self._paginate(f"/repos/{self.repo}/pulls/{pr_number}/files", max_pages=30)

    def compare_commits(self, base_sha: str, head_sha: str) -> dict[str, Any]:
        b = urllib.parse.quote(base_sha, safe="")
        h = urllib.parse.quote(head_sha, safe="")
        return self._request("GET", f"/repos/{self.repo}/compare/{b}...{h}")

    def get_file_text(self, filepath: str, ref: str | None = None) -> str | None:
        """Fetch a UTF-8 file (e.g. `.github/ai-reviewer.toml`) from the repo via Contents API."""
        clean_path = filepath.lstrip("/")
        encoded_path = "/".join(urllib.parse.quote(seg, safe="") for seg in clean_path.split("/"))
        url_path = f"/repos/{self.repo}/contents/{encoded_path}"
        if ref:
            url_path += f"?ref={urllib.parse.quote(ref, safe='')}"
        try:
            data = self._request("GET", url_path)
        except GitHubAPIError as exc:
            if exc.status_code == 404:
                return None
            raise
        if not isinstance(data, dict) or data.get("encoding") != "base64":
            return None
        raw_b64 = str(data.get("content") or "")
        try:
            return base64.b64decode(raw_b64).decode("utf-8")
        except Exception:
            return None

    def list_issue_comments(self, pr_number: int) -> list[dict[str, Any]]:
        return self._paginate(f"/repos/{self.repo}/issues/{pr_number}/comments", max_pages=10)

    def upsert_issue_comment(
        self, pr_number: int, body: str, comment_id: int | None = None
    ) -> dict[str, Any]:
        if comment_id is not None:
            return self._request(
                "PATCH",
                f"/repos/{self.repo}/issues/comments/{comment_id}",
                payload={"body": body},
            )
        return self._request(
            "POST",
            f"/repos/{self.repo}/issues/{pr_number}/comments",
            payload={"body": body},
        )

    def list_review_comments(self, pr_number: int) -> list[dict[str, Any]]:
        return self._paginate(f"/repos/{self.repo}/pulls/{pr_number}/comments", max_pages=10)

    def create_review(
        self,
        pr_number: int,
        commit_id: str,
        body: str,
        comments: list[dict[str, Any]],
        event: str = "COMMENT",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "commit_id": commit_id,
            "event": event,
            "body": body,
            "comments": comments,
        }
        return self._request(
            "POST", f"/repos/{self.repo}/pulls/{pr_number}/reviews", payload=payload
        )

    def add_issue_comment_reaction(self, comment_id: int, reaction: str = "eyes") -> None:
        try:
            self._request(
                "POST",
                f"/repos/{self.repo}/issues/comments/{comment_id}/reactions",
                payload={"content": reaction},
            )
        except GitHubAPIError:
            pass

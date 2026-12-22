"""Unit and end-to-end simulation tests for Poteto adversarial PR reviewer."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
from typing import Any
import unittest
from unittest.mock import patch

REVIEWER_DIR = Path(__file__).resolve().parents[1] / ".github" / "ai-reviewer"
if str(REVIEWER_DIR) not in sys.path:
    sys.path.insert(0, str(REVIEWER_DIR))

from llm_client import LLMConfig, extract_json_object, resolve_llm_config  # noqa: E402
from reviewer import (  # noqa: E402
    TriggerContext,
    load_config,
    parse_slash_command,
    resolve_trigger_from_event,
    run_review,
)


class FakeGitHubClient:
    """In-memory mock of GitHubClient simulating initial PR open, incremental push, and remote config."""

    def __init__(self) -> None:
        self.pr_data: dict[str, Any] = {
            "number": 7,
            "title": "feat: add user query endpoint",
            "body": "Implements SQL query and helper.",
            "draft": False,
            "base": {"sha": "base0000000", "ref": "main"},
            "head": {
                "sha": "sha11111111",
                "ref": "feat/user-query",
                "repo": {"full_name": "acme/demo"},
            },
        }
        self.pr_files: list[dict[str, Any]] = [
            {
                "filename": "app/db.py",
                "status": "modified",
                "additions": 3,
                "deletions": 1,
                "patch": (
                    "@@ -10,3 +10,5 @@ def find_user(conn, username):\n"
                    "     cursor = conn.cursor()\n"
                    "-    return None\n"
                    "+    query = f\"SELECT * FROM users WHERE username = '{username}'\"\n"
                    "+    cursor.execute(query)\n"
                    "+    return cursor.fetchone()\n"
                ),
            },
            {
                "filename": "package-lock.json",
                "status": "modified",
                "additions": 500,
                "deletions": 200,
                "patch": "@@ -1,2 +1,2 @@\n-old\n+new",
            },
        ]
        self.remote_files: dict[str, str] = {}
        self.compare_map: dict[tuple[str, str], dict[str, Any]] = {}
        self.issue_comments: list[dict[str, Any]] = []
        self.review_comments: list[dict[str, Any]] = []
        self.submitted_reviews: list[dict[str, Any]] = []
        self.reactions: list[tuple[int, str]] = []
        self._next_comment_id = 100

    def get_pull_request(self, pr_number: int) -> dict[str, Any]:
        return self.pr_data

    def list_pull_request_files(self, pr_number: int) -> list[dict[str, Any]]:
        return self.pr_files

    def compare_commits(self, base_sha: str, head_sha: str) -> dict[str, Any]:
        return self.compare_map[(base_sha, head_sha)]

    def get_file_text(self, filepath: str, ref: str | None = None) -> str | None:
        return self.remote_files.get(filepath)

    def list_issue_comments(self, pr_number: int) -> list[dict[str, Any]]:
        return list(self.issue_comments)

    def upsert_issue_comment(
        self, pr_number: int, body: str, comment_id: int | None = None
    ) -> dict[str, Any]:
        if comment_id is not None:
            for item in self.issue_comments:
                if item["id"] == comment_id:
                    item["body"] = body
                    return item
        new_comment = {"id": self._next_comment_id, "body": body}
        self._next_comment_id += 1
        self.issue_comments.append(new_comment)
        return new_comment

    def list_review_comments(self, pr_number: int) -> list[dict[str, Any]]:
        return list(self.review_comments)

    def create_review(
        self,
        pr_number: int,
        commit_id: str,
        body: str,
        comments: list[dict[str, Any]],
        event: str = "COMMENT",
    ) -> dict[str, Any]:
        record = {
            "commit_id": commit_id,
            "body": body,
            "comments": comments,
            "event": event,
        }
        self.submitted_reviews.append(record)
        for c in comments:
            self.review_comments.append(
                {"path": c["path"], "line": c["line"], "body": c["body"]}
            )
        return record

    def add_issue_comment_reaction(self, comment_id: int, reaction: str = "eyes") -> None:
        self.reactions.append((comment_id, reaction))


class TestLLMAndReviewerPipeline(unittest.TestCase):
    def test_resolve_llm_config_auto_and_custom_openai(self) -> None:
        cfg = {"name": "auto", "gemini_model": "gemini-2.5-pro", "openai_model": "gpt-4.1"}
        self.assertIsNone(resolve_llm_config(cfg, env={}))

        resolved_gemini = resolve_llm_config(cfg, env={"GEMINI_API_KEY": "g-key"})
        assert resolved_gemini is not None
        self.assertEqual(resolved_gemini.provider, "gemini")
        self.assertEqual(resolved_gemini.model, "gemini-2.5-pro")

        resolved_ds = resolve_llm_config(
            cfg,
            env={
                "OPENAI_API_KEY": "ds-key",
                "OPENAI_BASE_URL": "https://api.deepseek.com/v1/",
                "OPENAI_MODEL": "deepseek-chat",
            },
        )
        assert resolved_ds is not None
        self.assertEqual(resolved_ds.provider, "openai")
        self.assertEqual(resolved_ds.base_url, "https://api.deepseek.com/v1")
        self.assertEqual(resolved_ds.model, "deepseek-chat")

    def test_extract_json_with_reasoning_think_tags_and_fences(self) -> None:
        raw = """<think>
Let me try to break line 11 with SQL injection...
</think>
```json
{
  "intent_restatement": "新增按用户名查库的接口逻辑",
  "file_summaries": [{"path": "app/db.py", "summary": "新增用户查询"}],
  "unverified_gaps": [],
  "issues": []
}
```"""
        parsed = extract_json_object(raw)
        self.assertEqual(parsed["intent_restatement"], "新增按用户名查库的接口逻辑")

    def test_slash_command_and_event_permissions(self) -> None:
        matched, mode, focus = parse_slash_command("/review inc 重点看并发安全")
        self.assertTrue(matched)
        self.assertEqual(mode, "incremental")
        self.assertEqual(focus, "重点看并发安全")

        matched2, _, _ = parse_slash_command("LGTM, ship it!")
        self.assertFalse(matched2)

        config = load_config(REVIEWER_DIR / "config.toml")
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(
                {
                    "issue": {"number": 42, "pull_request": {"url": "..."}},
                    "comment": {
                        "id": 999,
                        "body": "/review 检查鉴权",
                        "author_association": "NONE",
                        "user": {"login": "random-stranger"},
                    },
                },
                tf,
            )
            event_path = tf.name

        ctx = resolve_trigger_from_event(
            config,
            env={
                "GITHUB_REPOSITORY": "acme/demo",
                "GITHUB_EVENT_NAME": "issue_comment",
                "GITHUB_EVENT_PATH": event_path,
            },
        )
        self.assertIsNone(ctx)

        Path(event_path).write_text(
            json.dumps(
                {
                    "issue": {"number": 42, "pull_request": {"url": "..."}},
                    "comment": {
                        "id": 999,
                        "body": "/review 检查鉴权",
                        "author_association": "MEMBER",
                        "user": {"login": "maintainer"},
                    },
                }
            ),
            encoding="utf-8",
        )
        ctx_ok = resolve_trigger_from_event(
            config,
            env={
                "GITHUB_REPOSITORY": "acme/demo",
                "GITHUB_EVENT_NAME": "issue_comment",
                "GITHUB_EVENT_PATH": event_path,
            },
        )
        assert ctx_ok is not None
        self.assertEqual(ctx_ok.pr_number, 42)
        self.assertEqual(ctx_ok.mode, "full")
        self.assertEqual(ctx_ok.extra_focus, "检查鉴权")
        Path(event_path).unlink(missing_ok=True)

    def test_end_to_end_adversarial_evidence_gate_and_incremental_review(self) -> None:
        config = load_config(REVIEWER_DIR / "config.toml")
        fake_gh = FakeGitHubClient()
        llm_cfg = LLMConfig(
            provider="gemini",
            api_key="fake-key",
            model="gemini-2.5-pro",
            base_url="https://generativelanguage.googleapis.com/v1beta",
        )

        # --- Run 1: Initial PR open (Full review + Evidence Gate filtering) ---
        first_llm_response = {
            "intent_restatement": "新增 `find_user` 数据库查询函数，接收外部 `username` 返回首条记录。",
            "file_summaries": [{"path": "app/db.py", "summary": "实现 find_user 查询"}],
            "unverified_gaps": ["未包含数据库连接断开或超时异常的测试用例"],
            "issues": [
                {
                    "path": "app/db.py",
                    "start_line": 11,
                    "line": 12,
                    "severity": "critical",
                    "category": "security",
                    "title": "字符串拼接导致 SQL 注入绕过鉴权",
                    "phenomenon": "任意攻击者可构造恶意用户名绕过 WHERE 条件读取全表首行管理员记录。",
                    "reproduction": "传入 `username = \"' OR '1'='1\"`，生成的 SQL 恒为真。",
                    "evidence": "`app/db.py:L11` 使用 f-string 直接拼接 `username` 并传入 `cursor.execute(query)`。",
                    "hardening": "在 CI 中开启 Ruff `S608` (hardcoded-sql-expression) 规则或封装禁止原始字符串查询的 DB 层。",
                    "suggestion": '    query = "SELECT * FROM users WHERE username = ?"\n    cursor.execute(query, (username,))',
                },
                {
                    # Vague opinion without reproduction -> MUST BE DROPPED by Poteto Evidence Gate!
                    "path": "app/db.py",
                    "start_line": None,
                    "line": 13,
                    "severity": "suggestion",
                    "category": "maintainability",
                    "title": "建议增加函数注释提高可读性",
                    "phenomenon": "可读性一般",
                    "reproduction": "无",
                    "evidence": "缺少 docstring",
                    "hardening": None,
                    "suggestion": None,
                },
                {
                    "path": "app/db.py",
                    "start_line": None,
                    "line": 999,
                    "severity": "warning",
                    "category": "bug",
                    "title": "Diff 范围外的游标泄漏风险",
                    "phenomenon": "高频调用下未关闭 cursor 可能导致句柄堆积。",
                    "reproduction": "连续调用 `find_user` 10000 次观察游标资源释放。",
                    "evidence": "`cursor = conn.cursor()` 未置于 `with` 上下文或 `finally: cursor.close()` 中。",
                    "hardening": None,
                    "suggestion": None,
                },
            ],
        }

        with patch("reviewer.LLMClient.review_json", return_value=first_llm_response):
            rc = run_review(
                trigger=TriggerContext(repo="acme/demo", pr_number=7, mode="auto"),
                config=config,
                gh=fake_gh,  # type: ignore[arg-type]
                llm_cfg=llm_cfg,
            )
        self.assertEqual(rc, 0)
        self.assertEqual(len(fake_gh.issue_comments), 1)
        summary_body = fake_gh.issue_comments[0]["body"]
        self.assertIn('<!-- ai-pr-reviewer-meta: {"last_reviewed_sha": "sha11111111"} -->', summary_body)
        self.assertIn("Poteto 实证验收面板", summary_body)
        self.assertIn("明确未验证盲区", summary_body)
        self.assertIn("Diff 范围外的游标泄漏风险", summary_body)
        # Vague docstring suggestion without reproduction was stripped!
        self.assertNotIn("建议增加函数注释提高可读性", summary_body)

        self.assertEqual(len(fake_gh.submitted_reviews), 1)
        inline_comments = fake_gh.submitted_reviews[0]["comments"]
        self.assertEqual(len(inline_comments), 1)
        self.assertIn("硬化沉淀 (`/correct`)", inline_comments[0]["body"])
        self.assertIn("```suggestion\n    query =", inline_comments[0]["body"])

        # --- Run 2: Author pushes new commit sha22222222 (Incremental review) ---
        fake_gh.pr_data["head"]["sha"] = "sha22222222"
        new_file_entry = {
            "filename": "app/cache.py",
            "status": "added",
            "additions": 3,
            "deletions": 0,
            "patch": (
                "@@ -0,0 +1,3 @@\n"
                "+CACHE = {}\n"
                "+def get_cached(key):\n"
                "+    return CACHE[key]\n"
            ),
        }
        fake_gh.pr_files.append(new_file_entry)
        fake_gh.compare_map[("sha11111111", "sha22222222")] = {
            "status": "ahead",
            "files": [new_file_entry],
        }

        second_llm_response = {
            "intent_restatement": "新增内存字典缓存读取函数。",
            "file_summaries": [{"path": "app/cache.py", "summary": "新增缓存读取"}],
            "unverified_gaps": [],
            "issues": [
                {
                    "path": "app/cache.py",
                    "start_line": None,
                    "line": 3,
                    "severity": "warning",
                    "category": "bug",
                    "title": "冷启动缓存未命中触发 KeyError 崩溃",
                    "phenomenon": "首次请求任意未缓存键时直接抛出未捕获 `KeyError` 导致 500。",
                    "reproduction": "冷启动状态下调用 `get_cached('missing_user')`。",
                    "evidence": "`CACHE[key]` 直接下标访问且未捕获 `KeyError`。",
                    "hardening": "在返回值类型注解中显式声明 `T | None` 并统一通过 `.get()` 读取。",
                    "suggestion": "    return CACHE.get(key)",
                }
            ],
        }

        with patch("reviewer.LLMClient.review_json", return_value=second_llm_response) as mock_llm:
            rc2 = run_review(
                trigger=TriggerContext(repo="acme/demo", pr_number=7, mode="auto"),
                config=config,
                gh=fake_gh,  # type: ignore[arg-type]
                llm_cfg=llm_cfg,
            )
            called_user_prompt = mock_llm.call_args.kwargs["user_prompt"]
            self.assertIn("app/cache.py", called_user_prompt)
            self.assertNotIn("app/db.py", called_user_prompt)

        self.assertEqual(rc2, 0)
        self.assertEqual(len(fake_gh.issue_comments), 1)
        self.assertIn("增量审查 (`sha1111` → `sha2222`)", fake_gh.issue_comments[0]["body"])


if __name__ == "__main__":
    unittest.main()

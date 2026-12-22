"""Unit tests for Antigravity native agent_cli.py scan filtering and command detection."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

REVIEWER_DIR = Path(__file__).resolve().parents[1] / ".github" / "ai-reviewer"
if str(REVIEWER_DIR) not in sys.path:
    sys.path.insert(0, str(REVIEWER_DIR))

from agent_cli import _detect_latest_slash_command  # noqa: E402


class TestAgentCLI(unittest.TestCase):
    def test_detect_latest_slash_command_respects_watermark_and_role(self) -> None:
        comments = [
            {
                "id": 10,
                "body": "/review full",
                "author_association": "OWNER",
            },
            {
                "id": 15,
                "body": "/review hack",
                "author_association": "NONE",
            },
            {
                "id": 20,
                "body": "/review inc 检查事务隔离",
                "author_association": "OWNER",
            },
        ]
        allowed = {"OWNER", "MEMBER", "COLLABORATOR"}
        cid, mode, focus = _detect_latest_slash_command(comments, 10, allowed)
        self.assertEqual(cid, 20)
        self.assertEqual(mode, "incremental")
        self.assertEqual(focus, "检查事务隔离")

        # Once comment #20 is recorded as processed, no new command triggers
        cid2, _, _ = _detect_latest_slash_command(comments, 20, allowed)
        self.assertIsNone(cid2)


if __name__ == "__main__":
    unittest.main()

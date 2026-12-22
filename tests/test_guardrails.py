"""Unit tests for Poteto Layer 1-2 deterministic guardrails and anti-slop checks."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

REVIEWER_DIR = Path(__file__).resolve().parents[1] / ".github" / "ai-reviewer"
if str(REVIEWER_DIR) not in sys.path:
    sys.path.insert(0, str(REVIEWER_DIR))

from diff_parser import parse_patch  # noqa: E402
from guardrails import run_deterministic_guardrails  # noqa: E402


class TestPotetoGuardrails(unittest.TestCase):
    def test_detects_bandaid_timers_unbounded_http_and_excuse_comments(self) -> None:
        ts_patch = parse_patch(
            "web/src/editor.tsx",
            (
                "@@ -10,2 +10,5 @@ export function syncUI() {\n"
                "   render();\n"
                "+  // HACK: 先这样延迟绕过闪烁\n"
                "+  // @ts-ignore\n"
                "+  setTimeout(() => releaseLock(), 0);\n"
            ),
            additions=3,
            deletions=0,
        )
        go_patch = parse_patch(
            "relay/upstream.go",
            (
                "@@ -20,2 +20,3 @@ func fetchModels(url string) {\n"
                "   _ = url\n"
                "+  resp, err := http.Get(url)\n"
            ),
            additions=1,
            deletions=0,
        )
        py_patch = parse_patch(
            "service/client.py",
            (
                "@@ -1,2 +1,4 @@\n"
                "+r1 = requests.get('https://api.example.com/v1')\n"
                "+r2 = requests.get('https://api.example.com/v1', timeout=5)\n"
            ),
            additions=2,
            deletions=0,
        )
        slop_md = parse_patch(
            "FIX_SUMMARY.md",
            "@@ -0,0 +1,2 @@\n+# Summary of my AI changes\n+Fixed everything.",
            status="added",
            additions=2,
            deletions=0,
        )

        report = run_deterministic_guardrails([ts_patch, go_patch, py_patch, slop_md])
        self.assertEqual(report.unrequested_markdown_files, ["FIX_SUMMARY.md"])
        self.assertFalse(report.has_test_cochange)
        self.assertEqual(report.source_files_changed, 3)

        titles = [item["title"] for item in report.deterministic_issues]
        self.assertTrue(any("setTimeout" in t for t in titles))
        self.assertTrue(any("@ts-ignore" in t for t in titles))
        self.assertTrue(any("妥协/辩护型" in t for t in titles))
        self.assertTrue(any("http.DefaultClient" in t for t in titles))
        # Only line 1 of service/client.py lacks timeout=; line 2 has timeout=5 so only 1 requests hit
        py_hits = [x for x in report.deterministic_issues if x["path"] == "service/client.py"]
        self.assertEqual(len(py_hits), 1)
        self.assertEqual(py_hits[0]["line"], 1)

    def test_custom_repo_forbidden_patterns_and_wide_pr_warning(self) -> None:
        go_file = parse_patch(
            "model/billing.go",
            "@@ -1,1 +1,2 @@\n func Deduct() {\n+\t_ = tx.Commit()\n",
            additions=500,
            deletions=50,
        )
        go_test = parse_patch(
            "model/billing_test.go",
            "@@ -1,1 +1,2 @@\n func TestDeduct(t *testing.T) {\n+\tt.Log(\"ok\")\n",
            additions=10,
            deletions=0,
        )
        cfg = {
            "enable_builtin_rules": True,
            "narrow_pr_max_lines": 400,
            "narrow_pr_max_files": 10,
            "forbidden_patterns": [
                {
                    "id": "no-ignored-commit",
                    "glob": "*.go",
                    "pattern": r"_\s*=\s*tx\.Commit\(",
                    "severity": "critical",
                    "category": "bug",
                    "title": "严禁忽略事务 Commit 错误",
                    "message": "会导致扣费或状态变更静默丢失。",
                }
            ],
        }
        report = run_deterministic_guardrails([go_file, go_test], cfg)
        self.assertTrue(report.has_test_cochange)
        self.assertIn("中等切片", report.slice_grade)
        self.assertTrue(
            any("no-ignored-commit" in x["title"] for x in report.deterministic_issues)
        )

    def test_reviewer_toml_does_not_self_trigger(self) -> None:
        toml_file = parse_patch(
            ".github/ai-reviewer.toml",
            '@@ -0,0 +1,2 @@\n+pattern = "sub2api管理员密钥.txt"\n',
            status="added",
            additions=1,
            deletions=0,
        )
        cfg = {
            "enable_builtin_rules": True,
            "forbidden_patterns": [
                {
                    "id": "secret-file-ref",
                    "glob": "*",
                    "pattern": r"sub2api管理员密钥\.txt",
                    "severity": "critical",
                    "category": "security",
                    "title": "禁止引用密钥文件",
                    "message": "敏感路径",
                }
            ],
        }
        report = run_deterministic_guardrails([toml_file], cfg)
        self.assertEqual(report.deterministic_issues, [])


if __name__ == "__main__":
    unittest.main()

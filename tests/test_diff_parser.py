"""Unit tests for unified diff parsing, line numbering, and GitHub hunk validation."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

REVIEWER_DIR = Path(__file__).resolve().parents[1] / ".github" / "ai-reviewer"
if str(REVIEWER_DIR) not in sys.path:
    sys.path.insert(0, str(REVIEWER_DIR))

from diff_parser import (  # noqa: E402
    parse_patch,
    should_ignore_file,
    validate_inline_comment_target,
)

SAMPLE_MULTI_HUNK_PATCH = """@@ -10,5 +10,6 @@ def authenticate(user, db):
     if not user:
         return False
-    sql = f"SELECT * FROM users WHERE name = '{user}'"
+    sql = "SELECT * FROM users WHERE name = ?"
+    params = (user,)
     return db.execute(sql)
\\ No newline at end of file
@@ -40,4 +41,5 @@ def close_conn(conn):
     if conn:
+        conn.commit()
         conn.close()"""


class TestDiffParser(unittest.TestCase):
    def test_parse_patch_line_numbers_and_no_newline_marker(self) -> None:
        parsed = parse_patch("src/auth.py", SAMPLE_MULTI_HUNK_PATCH)
        self.assertEqual(len(parsed.hunks), 2)

        h0 = parsed.hunks[0]
        # Context lines 10, 11; deleted old line 12; added lines 12, 13; context line 14
        self.assertEqual(h0.right_lines[10], "    if not user:")
        self.assertEqual(h0.right_lines[11], "        return False")
        self.assertEqual(h0.right_lines[12], '    sql = "SELECT * FROM users WHERE name = ?"')
        self.assertEqual(h0.right_lines[13], "    params = (user,)")
        self.assertEqual(h0.right_lines[14], "    return db.execute(sql)")
        self.assertEqual(h0.added_lines, {12, 13})

        # Second hunk starts at new line 41
        h1 = parsed.hunks[1]
        self.assertIn(41, h1.right_lines)
        self.assertIn(42, h1.right_lines)
        self.assertIn(43, h1.right_lines)
        self.assertIn(42, h1.added_lines)

        annotated = parsed.render_annotated_patch()
        self.assertIn("+ [L12] |     sql =", annotated)
        self.assertIn("- [OLD] |     sql = f", annotated)
        self.assertIn("  [META] | \\ No newline at end of file", annotated)

    def test_validate_inline_comment_target(self) -> None:
        parsed = parse_patch("src/auth.py", SAMPLE_MULTI_HUNK_PATCH)

        # Single line in hunk 0
        ok, start, end, reason = validate_inline_comment_target(parsed, line=12)
        self.assertTrue(ok)
        self.assertIsNone(start)
        self.assertEqual(end, 12)
        self.assertEqual(reason, "")

        # Multi-line suggestion within hunk 0 (L12..L14)
        ok, start, end, _ = validate_inline_comment_target(
            parsed, line=14, start_line=12, has_suggestion=True
        )
        self.assertTrue(ok)
        self.assertEqual(start, 12)
        self.assertEqual(end, 14)

        # Multi-line suggestion crossing hunk 0 -> hunk 1 MUST be rejected so code isn't corrupted
        ok, _, _, reason = validate_inline_comment_target(
            parsed, line=42, start_line=12, has_suggestion=True
        )
        self.assertFalse(ok)
        self.assertIn("跨越", reason)

        # Non-suggestion comment crossing hunk boundary safely anchors to end line
        ok, start, end, _ = validate_inline_comment_target(
            parsed, line=42, start_line=12, has_suggestion=False
        )
        self.assertTrue(ok)
        self.assertIsNone(start)
        self.assertEqual(end, 42)

        # Line outside diff hunks is rejected for inline posting
        ok, _, _, _ = validate_inline_comment_target(parsed, line=28)
        self.assertFalse(ok)

    def test_should_ignore_file(self) -> None:
        patterns = ["package-lock.json", "*.min.js", "dist/**", "*.lock"]
        self.assertTrue(should_ignore_file("package-lock.json", patterns))
        self.assertTrue(should_ignore_file("frontend/package-lock.json", patterns))
        self.assertTrue(should_ignore_file("assets/app.min.js", patterns))
        self.assertTrue(should_ignore_file("dist/bundle/index.js", patterns))
        self.assertTrue(should_ignore_file("Cargo.lock", patterns))
        self.assertFalse(should_ignore_file("src/auth/service.py", patterns))


if __name__ == "__main__":
    unittest.main()

"""Unified diff parser and GitHub Pull Request review line range validator."""

from __future__ import annotations

from dataclasses import dataclass, field
import fnmatch
import posixpath
import re

HUNK_HEADER_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? \+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@(?P<context>.*)$"
)


@dataclass
class DiffHunk:
    """Represents a single unified diff hunk and its valid RIGHT-side lines."""

    index: int
    header: str
    new_start: int
    new_count: int
    # Maps new-file line number -> raw code content (without leading '+' or ' ')
    right_lines: dict[int, str] = field(default_factory=dict)
    added_lines: set[int] = field(default_factory=set)
    annotated_lines: list[str] = field(default_factory=list)


@dataclass
class ParsedFileDiff:
    """Parsed representation of a changed file's unified diff patch."""

    filename: str
    status: str = "modified"
    previous_filename: str | None = None
    additions: int = 0
    deletions: int = 0
    hunks: list[DiffHunk] = field(default_factory=list)
    truncated: bool = False

    def render_annotated_patch(self, max_chars: int = 12000) -> str:
        """Render diff with explicit [L<num>] markers so LLMs never miscount line numbers."""
        blocks: list[str] = []
        for hunk in self.hunks:
            blocks.append(hunk.header)
            blocks.extend(hunk.annotated_lines)
        text = "\n".join(blocks)
        if max_chars > 0 and len(text) > max_chars:
            self.truncated = True
            return text[:max_chars] + "\n... [diff truncated due to length limit]"
        return text

    def find_hunk_for_right_line(self, line: int) -> DiffHunk | None:
        """Return the DiffHunk containing `line` on the RIGHT (new file) side."""
        for hunk in self.hunks:
            if line in hunk.right_lines:
                return hunk
        return None


def should_ignore_file(filename: str, ignore_patterns: list[str]) -> bool:
    """Check whether `filename` matches any configured glob pattern."""
    normalized = filename.lstrip("./")
    basename = posixpath.basename(normalized)

    for raw_pattern in ignore_patterns:
        pattern = raw_pattern.strip()
        if not pattern:
            continue
        # Handle directory prefix patterns like "dist/**"
        if pattern.endswith("/**"):
            prefix = pattern[:-3].rstrip("/")
            if normalized == prefix or normalized.startswith(prefix + "/"):
                return True
        if fnmatch.fnmatchcase(normalized, pattern):
            return True
        if "/" not in pattern and fnmatch.fnmatchcase(basename, pattern):
            return True
    return False


def parse_patch(
    filename: str,
    patch: str | None,
    status: str = "modified",
    previous_filename: str | None = None,
    additions: int = 0,
    deletions: int = 0,
) -> ParsedFileDiff:
    """Parse a GitHub unified diff `patch` string into structured hunks with line numbers."""
    parsed = ParsedFileDiff(
        filename=filename,
        status=status,
        previous_filename=previous_filename,
        additions=additions,
        deletions=deletions,
    )
    if not patch:
        return parsed

    current_hunk: DiffHunk | None = None
    old_line = 0
    new_line = 0

    for raw_line in patch.splitlines():
        match = HUNK_HEADER_RE.match(raw_line)
        if match:
            new_start = int(match.group("new_start"))
            new_count = int(match.group("new_count") or "1")
            old_line = int(match.group("old_start"))
            new_line = new_start
            current_hunk = DiffHunk(
                index=len(parsed.hunks),
                header=raw_line,
                new_start=new_start,
                new_count=new_count,
            )
            parsed.hunks.append(current_hunk)
            continue

        if current_hunk is None:
            continue

        if raw_line.startswith("\\"):
            # "\ No newline at end of file" — does not advance line counters
            current_hunk.annotated_lines.append(f"  [META] | {raw_line}")
        elif raw_line.startswith("+"):
            content = raw_line[1:]
            current_hunk.right_lines[new_line] = content
            current_hunk.added_lines.add(new_line)
            current_hunk.annotated_lines.append(f"+ [L{new_line}] | {content}")
            new_line += 1
        elif raw_line.startswith("-"):
            content = raw_line[1:]
            current_hunk.annotated_lines.append(f"- [OLD] | {content}")
            old_line += 1
        else:
            content = raw_line[1:] if raw_line.startswith(" ") else raw_line
            current_hunk.right_lines[new_line] = content
            current_hunk.annotated_lines.append(f"  [L{new_line}] | {content}")
            old_line += 1
            new_line += 1

    return parsed


def validate_inline_comment_target(
    pr_file_diff: ParsedFileDiff | None,
    line: int,
    start_line: int | None = None,
    has_suggestion: bool = False,
) -> tuple[bool, int | None, int, str]:
    """Validate an inline comment's line range against GitHub's PR diff rules.

    GitHub's Pull Request Review API requires:
    1. `line` must exist on the RIGHT side of one of the PR's current diff hunks.
    2. If `start_line` (< `line`) is specified, `start_line` must belong to the
       EXACT SAME diff hunk on the RIGHT side.
    3. For `suggestion` blocks, `[start_line..line]` replaces every line in that
       inclusive range, so shrinking `start_line` silently would corrupt code.

    Returns:
        (is_valid_inline, normalized_start_line, normalized_end_line, fallback_reason)
    """
    if pr_file_diff is None or not pr_file_diff.hunks:
        return False, start_line, line, "目标文件不在当前 PR 的可评论 Diff 范围内"

    if line <= 0:
        return False, start_line, line, "行号无效"

    end_hunk = pr_file_diff.find_hunk_for_right_line(line)
    if end_hunk is None:
        return False, start_line, line, f"行 L{line} 不在当前 PR 的 Diff Hunk 上下文中"

    if start_line is None or start_line == line:
        return True, None, line, ""

    if start_line > line:
        if has_suggestion:
            return False, start_line, line, f"多行建议区间起始行 L{start_line} 大于结束行 L{line}"
        start_line, line = line, start_line
        end_hunk = pr_file_diff.find_hunk_for_right_line(line)
        if end_hunk is None:
            return False, start_line, line, f"交换后结束行 L{line} 不在 Diff Hunk 中"

    if start_line not in end_hunk.right_lines:
        if has_suggestion:
            # Never alter line span of a code replacement suggestion!
            return (
                False,
                start_line,
                line,
                f"多行代码替换建议跨越了不同的 Diff Hunk (L{start_line}-L{line})",
            )
        # Safe to anchor a text-only comment on the end line alone
        return True, None, line, ""

    # For suggestion blocks, also verify all intermediate lines exist in right_lines
    if has_suggestion:
        for ln in range(start_line, line + 1):
            if ln not in end_hunk.right_lines:
                return (
                    False,
                    start_line,
                    line,
                    f"建议替换区间 L{start_line}-L{line} 中包含缺失行 L{ln}",
                )

    return True, start_line, line, ""

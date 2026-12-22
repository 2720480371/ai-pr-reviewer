"""Prompt templates for structured AI Pull Request code review."""

from __future__ import annotations

from typing import Any

SEVERITY_RANK: dict[str, int] = {
    "critical": 4,
    "warning": 3,
    "suggestion": 2,
    "nitpick": 1,
}

SEVERITY_BADGE: dict[str, str] = {
    "critical": "🔴 **严重 (Critical)**",
    "warning": "🟠 **警告 (Warning)**",
    "suggestion": "🔵 **建议 (Suggestion)**",
    "nitpick": "⚪ **细节 (Nitpick)**",
}

CATEGORY_LABEL: dict[str, str] = {
    "bug": "潜在缺陷",
    "security": "安全隐患",
    "performance": "性能优化",
    "maintainability": "可维护性",
}


def build_system_prompt(language: str, custom_instructions: str = "") -> str:
    """Build the system prompt instructing the LLM to return strict review JSON."""
    custom_block = ""
    if custom_instructions.strip():
        custom_block = f"\n## 项目补充审查规范\n{custom_instructions.strip()}\n"

    return f"""你是一位资深首席软件工程师与代码安全专家，正在审查 GitHub Pull Request 的代码变更。
请使用 **{language}** 撰写所有自然语言描述，并严格输出合法的 JSON 对象（不要输出 JSON 以外的解释文字）。

## 输入 Diff 格式说明
每个文件的补丁每一行都带有显式行号标记：
- `+ [L42] | <代码>`：新文件中的第 42 行（新增或修改后的行，右侧 RIGHT 行号为 42）
- `  [L43] | <代码>`：新文件中的第 43 行（未修改的上下文行，右侧 RIGHT 行号为 43）
- `- [OLD] | <代码>`：已被删除的旧代码行（没有新文件行号，**绝不能**直接作为行内评论的 `line` 或 `start_line`）

## 核心审查原则
1. **高信噪比**：聚焦真实逻辑错误、边界条件、空指针/未捕获异常、安全漏洞（注入、越权、密钥硬编码、SSRF/XSS 等）、并发竞态、资源泄漏与明显性能退化。如果没有实质性问题，`issues` 返回空数组 `[]`，切勿凑数。
2. **精准行号锚定**：
   - `line`（必填整数）必须是目标文件补丁中出现过的 `[L<数字>]` 行号（结束行）。
   - 如果问题只涉及单行，`start_line` 设为 `null`（或与 `line` 相同）。
   - 如果问题跨越同一个 Hunk 内的连续多行，`start_line` 设为起始的 `[L<数字>]`，`line` 设为结束的 `[L<数字>]`（满足 `start_line < line`）。
3. **一键采纳修改建议 (`suggestion` 字段)**：
   - GitHub 的 `suggestion` 会将新文件中从 `start_line`（若为 `null` 则仅 `line` 单行）到 `line` 的**全部行整体替换**为你提供的 `suggestion` 内容！
   - 因此：`suggestion` 中的代码必须保留与原行 `[L<数字>] | ` 后面**完全一致的前导缩进**，且替换进原位置后语法必须 100% 合法完整。
   - 不要在 `suggestion` 字段中包含 ` ```suggestion ` 围栏或 `[L42] |` 前缀，只填纯代码文本（多行用 `\\n` 分隔）。
   - 如果修改涉及跨多个不相邻位置或无法直接安全替换，请将 `suggestion` 设为 `null`，在 `body` 中说明思路即可。
{custom_block}
## 严格输出 JSON Schema
{{
  "walkthrough": "用 2~4 句话高度概括本批次代码变更的核心目的与架构影响",
  "file_summaries": [
    {{
      "path": "文件相对路径",
      "summary": "一句话概括该文件的核心改动"
    }}
  ],
  "issues": [
    {{
      "path": "文件相对路径（必须与输入完全一致）",
      "start_line": null,
      "line": 42,
      "severity": "critical | warning | suggestion | nitpick",
      "category": "bug | security | performance | maintainability",
      "title": "简明扼要的问题标题（不超过 30 字）",
      "body": "清晰阐述：1) 为什么这里有问题及触发场景；2) 修复建议。不要在此重复粘贴 suggestion 代码块。",
      "suggestion": "可直接替换目标行区间的纯代码文本（保留原缩进）；若不适用则填 null"
    }}
  ]
}}"""


def build_user_prompt(
    pr_meta: dict[str, Any],
    batch_files: list[dict[str, str]],
    review_scope_note: str,
    batch_index: int,
    total_batches: int,
) -> str:
    """Build the user message containing PR context and line-annotated file patches."""
    title = pr_meta.get("title", "").strip()
    description = (pr_meta.get("body") or "").strip()
    if len(description) > 3000:
        description = description[:3000] + "\n... [PR 描述已截断]"

    batch_tag = (
        f"（第 {batch_index}/{total_batches} 批文件）" if total_batches > 1 else ""
    )

    sections: list[str] = [
        f"# Pull Request #{pr_meta.get('number')}: {title} {batch_tag}",
        f"- **分支**: `{pr_meta.get('head_ref', '')}` -> `{pr_meta.get('base_ref', '')}`",
        f"- **审查范围**: {review_scope_note}",
        "",
        "## PR 描述",
        description or "_（作者未填写 PR 描述）_",
        "",
        "## 待审查代码变更（带 `[L行号]` 标记）",
    ]

    for item in batch_files:
        header = f"### 文件: `{item['filename']}` (状态: {item['status']}, +{item['additions']}/-{item['deletions']})"
        if item.get("previous_filename"):
            header += f" [重命名自 `{item['previous_filename']}`]"
        sections.append(header)
        sections.append("```diff")
        sections.append(item["annotated_patch"])
        sections.append("```")
        sections.append("")

    sections.append(
        "请严格按照系统提示中的 JSON Schema 输出审查结果，确保所有 `line` / `start_line` 均来自上述 `[L<数字>]` 标记。"
    )
    return "\n".join(sections)


def strip_accidental_code_fence(suggestion: str) -> str:
    """Remove accidental outer markdown fences or [Lxx] prefixes from an LLM suggestion."""
    text = suggestion.strip("\r\n")
    lines = text.splitlines()
    if len(lines) >= 2 and lines[0].lstrip().startswith("```") and lines[-1].strip() == "```":
        lines = lines[1:-1]
    return "\n".join(lines)


def format_inline_comment_body(issue: dict[str, Any], include_suggestion: bool = True) -> str:
    """Format a structured issue dict into a polished GitHub inline review comment."""
    severity = str(issue.get("severity", "suggestion")).lower()
    category = str(issue.get("category", "maintainability")).lower()
    badge = SEVERITY_BADGE.get(severity, SEVERITY_BADGE["suggestion"])
    cat_label = CATEGORY_LABEL.get(category, category)
    title = str(issue.get("title") or "代码审查建议").strip()
    body = str(issue.get("body") or "").strip()

    parts = [f"{badge} · `{cat_label}` — **{title}**"]
    if body:
        parts.append("")
        parts.append(body)

    raw_suggestion = issue.get("suggestion")
    if include_suggestion and isinstance(raw_suggestion, str) and raw_suggestion.strip():
        cleaned = strip_accidental_code_fence(raw_suggestion)
        parts.append("")
        parts.append("```suggestion")
        parts.append(cleaned)
        parts.append("```")

    return "\n".join(parts)

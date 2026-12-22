#!/usr/bin/env python3
"""AI Pull Request Reviewer — Main orchestrator for GitHub Actions & CLI."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sys
import tomllib
from typing import Any

# Allow running directly as `python3 .github/ai-reviewer/reviewer.py`
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from diff_parser import (  # noqa: E402
    ParsedFileDiff,
    parse_patch,
    should_ignore_file,
    validate_inline_comment_target,
)
from github_client import GitHubAPIError, GitHubClient  # noqa: E402
from llm_client import LLMClient, LLMConfig, LLMError, resolve_llm_config  # noqa: E402
from prompts import (  # noqa: E402
    CATEGORY_LABEL,
    SEVERITY_BADGE,
    SEVERITY_RANK,
    build_system_prompt,
    build_user_prompt,
    format_inline_comment_body,
)

STICKY_META_RE = re.compile(r"<!--\s*ai-pr-reviewer-meta:\s*(\{.*?\})\s*-->")
INLINE_MARKER = "<!-- ai-pr-reviewer-inline -->"
SLASH_REVIEW_RE = re.compile(
    r"^/review(?:\s+(full|inc|incremental))?(?:\s+(.*))?$",
    re.IGNORECASE,
)


@dataclass
class TriggerContext:
    """Normalized execution trigger parsed from GitHub Actions event or CLI flags."""

    repo: str
    pr_number: int
    mode: str  # "auto" | "full" | "incremental"
    is_manual_command: bool = False
    trigger_comment_id: int | None = None
    extra_focus: str = ""


def load_config(config_path: Path) -> dict[str, Any]:
    """Load reviewer configuration from TOML file, falling back to sensible defaults."""
    defaults: dict[str, Any] = {
        "provider": {
            "name": "auto",
            "gemini_model": "gemini-2.5-pro",
            "openai_model": "gpt-4.1",
            "temperature": 0.2,
            "timeout_seconds": 120,
            "max_retries": 3,
        },
        "review": {
            "language": "简体中文",
            "max_files": 25,
            "max_patch_chars_per_file": 12000,
            "max_batch_chars": 36000,
            "max_inline_comments": 15,
            "min_severity": "suggestion",
            "review_draft_prs": False,
            "allowed_trigger_associations": ["OWNER", "MEMBER", "COLLABORATOR"],
            "ignore_patterns": ["*.lock", "package-lock.json", "pnpm-lock.yaml", "yarn.lock"],
            "custom_instructions": "",
        },
    }
    if not config_path.is_file():
        return defaults

    with config_path.open("rb") as fh:
        loaded = tomllib.load(fh)

    for section in ("provider", "review"):
        if isinstance(loaded.get(section), dict):
            defaults[section].update(loaded[section])
    return defaults


def parse_slash_command(comment_body: str) -> tuple[bool, str, str]:
    """Parse `/review [full|inc] [focus note]` from the first non-empty line of a comment.

    Returns:
        (matched, mode, extra_focus)
    """
    lines = [ln.strip() for ln in comment_body.strip().splitlines() if ln.strip()]
    if not lines:
        return False, "full", ""
    match = SLASH_REVIEW_RE.match(lines[0])
    if not match:
        return False, "full", ""

    raw_mode = (match.group(1) or "full").lower()
    mode = "incremental" if raw_mode in ("inc", "incremental") else "full"
    extra_focus = (match.group(2) or "").strip()
    if len(lines) > 1 and not extra_focus:
        extra_focus = " ".join(lines[1:])[:500].strip()
    return True, mode, extra_focus


def resolve_trigger_from_event(
    config: dict[str, Any], env: dict[str, str] | None = None
) -> TriggerContext | None:
    """Inspect GITHUB_EVENT_NAME and GITHUB_EVENT_PATH to build TriggerContext."""
    environ = env if env is not None else dict(os.environ)
    repo = (environ.get("GITHUB_REPOSITORY") or "").strip()
    event_name = (environ.get("GITHUB_EVENT_NAME") or "").strip()
    event_path = (environ.get("GITHUB_EVENT_PATH") or "").strip()

    if not repo or not event_name or not event_path or not Path(event_path).is_file():
        raise RuntimeError(
            "未检测到完整的 GitHub Actions 事件环境变量；本地调试请传入 --repo 与 --pr 参数。"
        )

    event = json.loads(Path(event_path).read_text(encoding="utf-8"))

    if event_name in ("pull_request", "pull_request_target"):
        pr = event.get("pull_request") or {}
        pr_number = int(pr["number"])
        action = event.get("action", "")
        print(f"[INFO] 收到 {event_name}.{action} 事件 -> PR #{pr_number}")
        return TriggerContext(repo=repo, pr_number=pr_number, mode="auto")

    if event_name == "issue_comment":
        issue = event.get("issue") or {}
        if "pull_request" not in issue:
            print("[INFO] 评论不属于 Pull Request，跳过。")
            return None

        comment = event.get("comment") or {}
        matched, mode, extra_focus = parse_slash_command(comment.get("body") or "")
        if not matched:
            print("[INFO] 评论未包含 /review 指令，跳过。")
            return None

        association = (comment.get("author_association") or "NONE").upper()
        allowed = {
            a.upper() for a in config["review"].get("allowed_trigger_associations", [])
        }
        if allowed and association not in allowed:
            user_login = (comment.get("user") or {}).get("login", "unknown")
            print(
                f"[WARN] 用户 @{user_login} 的角色 ({association}) 不在允许触发列表 {sorted(allowed)} 中，拒绝执行 /review。"
            )
            return None

        pr_number = int(issue["number"])
        comment_id = int(comment["id"])
        print(
            f"[INFO] 收到手动评论指令 /review (mode={mode}, focus={extra_focus!r}) -> PR #{pr_number}"
        )
        return TriggerContext(
            repo=repo,
            pr_number=pr_number,
            mode=mode,
            is_manual_command=True,
            trigger_comment_id=comment_id,
            extra_focus=extra_focus,
        )

    if event_name == "workflow_dispatch":
        inputs = event.get("inputs") or {}
        pr_raw = str(inputs.get("pr_number") or "").strip()
        if not pr_raw.isdigit():
            raise RuntimeError("workflow_dispatch 缺少有效的 pr_number 输入参数。")
        mode = str(inputs.get("mode") or "full").strip().lower()
        if mode not in ("auto", "full", "incremental"):
            mode = "full"
        return TriggerContext(
            repo=repo,
            pr_number=int(pr_raw),
            mode=mode,
            is_manual_command=True,
            extra_focus=str(inputs.get("focus") or "").strip(),
        )

    print(f"[INFO] 不支持的事件类型 {event_name!r}，跳过。")
    return None


def find_existing_sticky_comment(
    comments: list[dict[str, Any]],
) -> tuple[int | None, dict[str, Any]]:
    """Locate our existing sticky summary comment and decode its hidden JSON metadata."""
    for comment in reversed(comments):
        body = comment.get("body") or ""
        match = STICKY_META_RE.search(body)
        if match:
            meta: dict[str, Any] = {}
            try:
                meta = json.loads(match.group(1))
            except json.JSONDecodeError:
                pass
            return int(comment["id"]), meta
    return None, {}


def collect_existing_inline_signatures(
    review_comments: list[dict[str, Any]],
) -> set[tuple[str, int]]:
    """Collect (path, line) pairs already commented on by AI Reviewer to prevent duplicates."""
    seen: set[tuple[str, int]] = set()
    for rc in review_comments:
        body = rc.get("body") or ""
        if INLINE_MARKER not in body:
            continue
        path = rc.get("path") or ""
        line = rc.get("line") or rc.get("original_line")
        if path and isinstance(line, int):
            seen.add((path, line))
    return seen


def build_batches(
    files: list[ParsedFileDiff],
    max_patch_chars_per_file: int,
    max_batch_chars: int,
) -> list[list[dict[str, str]]]:
    """Group parsed file diffs into token-safe batches for the LLM."""
    batches: list[list[dict[str, str]]] = []
    current_batch: list[dict[str, str]] = []
    current_chars = 0

    for pf in files:
        annotated = pf.render_annotated_patch(max_chars=max_patch_chars_per_file)
        if not annotated.strip():
            continue
        entry = {
            "filename": pf.filename,
            "status": pf.status,
            "previous_filename": pf.previous_filename or "",
            "additions": str(pf.additions),
            "deletions": str(pf.deletions),
            "annotated_patch": annotated,
        }
        entry_len = len(annotated) + len(pf.filename) + 80
        if current_batch and (current_chars + entry_len > max_batch_chars):
            batches.append(current_batch)
            current_batch = [entry]
            current_chars = entry_len
        else:
            current_batch.append(entry)
            current_chars += entry_len

    if current_batch:
        batches.append(current_batch)
    return batches


def format_sticky_summary(
    *,
    head_sha: str,
    llm_cfg: LLMConfig,
    scope_label: str,
    reviewed_count: int,
    ignored_count: int,
    walkthroughs: list[str],
    file_summaries: list[dict[str, str]],
    inline_issues: list[dict[str, Any]],
    fallback_issues: list[tuple[dict[str, Any], str]],
) -> str:
    """Render the sticky PR summary comment with hidden incremental SHA state."""
    meta_json = json.dumps({"last_reviewed_sha": head_sha}, ensure_ascii=False)
    short_sha = head_sha[:7]

    counts = {"critical": 0, "warning": 0, "suggestion": 0, "nitpick": 0}
    for item in inline_issues + [fb[0] for fb in fallback_issues]:
        sev = str(item.get("severity", "suggestion")).lower()
        counts[sev if sev in counts else "suggestion"] += 1
    total_issues = sum(counts.values())

    lines: list[str] = [
        f"<!-- ai-pr-reviewer-meta: {meta_json} -->",
        "## 🤖 AI PR 代码审查报告",
        "",
        (
            f"> **模型**: `{llm_cfg.provider} / {llm_cfg.model}` ｜ "
            f"**模式**: {scope_label} ｜ "
            f"**最新提交**: `{short_sha}` ｜ "
            f"**审查文件**: `{reviewed_count}` 个"
            + (f"（已过滤 `{ignored_count}` 个无需审查文件）" if ignored_count else "")
        ),
        "",
    ]

    if walkthroughs:
        lines.append("### 📋 变更摘要")
        for wt in walkthroughs:
            if wt.strip():
                lines.append(wt.strip())
        lines.append("")

    if file_summaries:
        lines.append("<details>")
        lines.append(f"<summary>📂 <b>文件改动一览（共 {len(file_summaries)} 个文件）</b></summary>")
        lines.append("")
        lines.append("| 文件路径 | 核心改动说明 |")
        lines.append("| :--- | :--- |")
        seen_paths: set[str] = set()
        for fs in file_summaries:
            p = str(fs.get("path") or "").strip()
            s = str(fs.get("summary") or "").replace("|", "\\|").replace("\n", " ").strip()
            if p and p not in seen_paths:
                seen_paths.add(p)
                lines.append(f"| `{p}` | {s} |")
        lines.append("")
        lines.append("</details>")
        lines.append("")

    lines.append("### 🔍 审查结论")
    if total_issues == 0:
        lines.append("✅ **本次变更未发现明显的逻辑缺陷、安全隐患或性能问题。**")
    else:
        summary_parts: list[str] = []
        if counts["critical"]:
            summary_parts.append(f"🔴 严重 `{counts['critical']}`")
        if counts["warning"]:
            summary_parts.append(f"🟠 警告 `{counts['warning']}`")
        if counts["suggestion"]:
            summary_parts.append(f"🔵 建议 `{counts['suggestion']}`")
        if counts["nitpick"]:
            summary_parts.append(f"⚪ 细节 `{counts['nitpick']}`")
        lines.append(
            f"共识别出 **{total_issues}** 项关注点（{' · '.join(summary_parts)}），"
            f"其中 **{len(inline_issues)}** 项已直接标注在对应代码行。"
        )
    lines.append("")

    if fallback_issues:
        lines.append("<details open>")
        lines.append(
            f"<summary>📌 <b>补充审查意见（共 {len(fallback_issues)} 项未直接挂载到 Diff 行）</b></summary>"
        )
        lines.append("")
        for issue, reason in fallback_issues:
            sev = str(issue.get("severity", "suggestion")).lower()
            badge = SEVERITY_BADGE.get(sev, SEVERITY_BADGE["suggestion"])
            cat = CATEGORY_LABEL.get(
                str(issue.get("category", "maintainability")).lower(), "可维护性"
            )
            path = issue.get("path") or "未知文件"
            line_no = issue.get("line")
            start_no = issue.get("start_line")
            loc = (
                f"`{path}:L{start_no}-L{line_no}`"
                if start_no and start_no != line_no
                else (f"`{path}:L{line_no}`" if line_no else f"`{path}`")
            )
            title = str(issue.get("title") or "代码建议").strip()
            body = str(issue.get("body") or "").strip()
            lines.append(f"#### {badge} · `{cat}` — {title}")
            lines.append(f"- **位置**: {loc} _（{reason}）_")
            if body:
                lines.append(f"- **说明**: {body}")
            suggestion = issue.get("suggestion")
            if isinstance(suggestion, str) and suggestion.strip():
                lines.append("")
                lines.append("```")
                lines.append(suggestion.strip("\r\n"))
                lines.append("```")
            lines.append("")
        lines.append("</details>")
        lines.append("")

    lines.extend(
        [
            "---",
            "> 💡 **指令提示**：推送新提交将自动触发**增量审查**；在评论区回复 `/review`（全量重审）、`/review inc`（增量审查）或 `/review <关注重点>` 可按需触发。",
        ]
    )
    return "\n".join(lines)


def write_step_summary(markdown_text: str) -> None:
    """Write the review summary to GitHub Actions Step Summary when running in CI."""
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    try:
        with Path(summary_path).open("a", encoding="utf-8") as fh:
            fh.write(markdown_text + "\n")
    except OSError:
        pass


def submit_inline_reviews_resilient(
    gh: GitHubClient,
    pr_number: int,
    head_sha: str,
    scope_label: str,
    review_comments_payload: list[dict[str, Any]],
    corresponding_issues: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], str]]:
    """Submit inline review comments in one batch, falling back to per-comment retry on HTTP 422.

    Returns any issues that GitHub rejected so they can be preserved in the sticky summary.
    """
    if not review_comments_payload:
        return []

    review_header = (
        f"🤖 **AI 代码行内审查**（{scope_label} · `{head_sha[:7]}`）"
        f"— 共 **{len(review_comments_payload)}** 条具体代码建议："
    )
    try:
        gh.create_review(
            pr_number=pr_number,
            commit_id=head_sha,
            body=review_header,
            comments=review_comments_payload,
            event="COMMENT",
        )
        return []
    except GitHubAPIError as exc:
        if exc.status_code != 422:
            raise
        print(
            f"[WARN] 批量提交行内评论遇到 HTTP 422，降级为逐条安全提交: {exc.body[:300]}"
        )

    rejected: list[tuple[dict[str, Any], str]] = []
    for payload_item, issue in zip(review_comments_payload, corresponding_issues):
        try:
            gh.create_review(
                pr_number=pr_number,
                commit_id=head_sha,
                body="",
                comments=[payload_item],
                event="COMMENT",
            )
        except GitHubAPIError as single_exc:
            print(
                f"[WARN] 单条评论挂载失败 ({payload_item.get('path')}:L{payload_item.get('line')}): {single_exc}"
            )
            rejected.append((issue, "GitHub Diff 行号挂载受限，已自动转为摘要展示"))
    return rejected


def run_review(
    trigger: TriggerContext,
    config: dict[str, Any],
    gh: GitHubClient,
    llm_cfg: LLMConfig,
    dry_run: bool = False,
) -> int:
    """Execute the full or incremental PR review pipeline."""
    if trigger.trigger_comment_id and not dry_run:
        gh.add_issue_comment_reaction(trigger.trigger_comment_id, "eyes")

    pr = gh.get_pull_request(trigger.pr_number)
    if pr.get("draft") and not trigger.is_manual_command:
        if not config["review"].get("review_draft_prs", False):
            print(
                f"[INFO] PR #{trigger.pr_number} 当前为草稿状态 (Draft)，跳过自动审查（可评论 /review 手动触发）。"
            )
            return 0

    head_sha = str((pr.get("head") or {}).get("sha") or "")
    base_sha = str((pr.get("base") or {}).get("sha") or "")
    if not head_sha:
        raise RuntimeError(f"无法获取 PR #{trigger.pr_number} 的 head SHA。")

    # Locate previous sticky summary comment (for incremental SHA tracking)
    issue_comments = gh.list_issue_comments(trigger.pr_number)
    sticky_comment_id, sticky_meta = find_existing_sticky_comment(issue_comments)
    last_reviewed_sha = str(sticky_meta.get("last_reviewed_sha") or "").strip()

    if (
        trigger.mode == "auto"
        and last_reviewed_sha
        and last_reviewed_sha == head_sha
    ):
        print(f"[INFO] 提交 {head_sha[:7]} 已审查过，无需重复执行。")
        return 0

    # Always fetch full PR file diffs so we have the authoritative GitHub hunk map
    pr_raw_files = gh.list_pull_request_files(trigger.pr_number)
    pr_diff_map: dict[str, ParsedFileDiff] = {}
    for rf in pr_raw_files:
        fname = rf.get("filename") or ""
        if fname:
            pr_diff_map[fname] = parse_patch(
                filename=fname,
                patch=rf.get("patch"),
                status=rf.get("status", "modified"),
                previous_filename=rf.get("previous_filename"),
                additions=int(rf.get("additions") or 0),
                deletions=int(rf.get("deletions") or 0),
            )

    # Determine whether to review incremental diff or full PR diff
    target_raw_files = pr_raw_files
    scope_label = f"全量审查 (`{base_sha[:7]}` → `{head_sha[:7]}`)"

    if trigger.mode in ("auto", "incremental") and last_reviewed_sha and last_reviewed_sha != head_sha:
        try:
            comp = gh.compare_commits(last_reviewed_sha, head_sha)
            comp_status = str(comp.get("status") or "")
            comp_files = comp.get("files") or []
            if comp_status == "identical":
                print(
                    f"[INFO] {last_reviewed_sha[:7]}..{head_sha[:7]} 无代码变更，跳过。"
                )
                return 0
            if comp_status == "ahead" and comp_files:
                target_raw_files = comp_files
                scope_label = (
                    f"增量审查 (`{last_reviewed_sha[:7]}` → `{head_sha[:7]}`)"
                )
                print(
                    f"[INFO] 启用增量审查: {last_reviewed_sha[:7]} -> {head_sha[:7]} (变更文件数: {len(comp_files)})"
                )
            else:
                scope_label = (
                    f"全量审查（检测到 Rebase / Force Push，`{base_sha[:7]}` → `{head_sha[:7]}`）"
                )
                print(
                    f"[INFO] Compare 状态为 {comp_status!r}，自动回退为全量 PR 审查。"
                )
        except GitHubAPIError as exc:
            scope_label = (
                f"全量审查（历史提交已重写，`{base_sha[:7]}` → `{head_sha[:7]}`）"
            )
            print(f"[WARN] 增量对比失败 ({exc.status_code})，自动回退为全量审查。")

    review_cfg = config["review"]
    ignore_patterns: list[str] = list(review_cfg.get("ignore_patterns") or [])
    max_files = int(review_cfg.get("max_files", 25))

    candidate_diffs: list[ParsedFileDiff] = []
    ignored_count = 0

    for rf in target_raw_files:
        fname = rf.get("filename") or ""
        status = rf.get("status", "modified")
        patch = rf.get("patch")
        if not fname or status == "removed" or not patch:
            ignored_count += 1
            continue
        if should_ignore_file(fname, ignore_patterns):
            ignored_count += 1
            continue
        parsed = parse_patch(
            filename=fname,
            patch=patch,
            status=status,
            previous_filename=rf.get("previous_filename"),
            additions=int(rf.get("additions") or 0),
            deletions=int(rf.get("deletions") or 0),
        )
        if parsed.hunks:
            candidate_diffs.append(parsed)
        else:
            ignored_count += 1

    if len(candidate_diffs) > max_files:
        print(
            f"[INFO] 待审查文件数 ({len(candidate_diffs)}) 超过上限 ({max_files})，仅审查前 {max_files} 个文件。"
        )
        ignored_count += len(candidate_diffs) - max_files
        candidate_diffs = candidate_diffs[:max_files]

    if not candidate_diffs:
        print("[INFO] 过滤后没有需要 AI 审查的代码文件，更新状态并结束。")
        empty_summary = format_sticky_summary(
            head_sha=head_sha,
            llm_cfg=llm_cfg,
            scope_label=scope_label,
            reviewed_count=0,
            ignored_count=ignored_count,
            walkthroughs=["本次提交仅包含删除文件、二进制资源或被配置忽略的锁定/生成文件，无需执行代码审查。"],
            file_summaries=[],
            inline_issues=[],
            fallback_issues=[],
        )
        if not dry_run:
            gh.upsert_issue_comment(trigger.pr_number, empty_summary, sticky_comment_id)
            if trigger.trigger_comment_id:
                gh.add_issue_comment_reaction(trigger.trigger_comment_id, "rocket")
        write_step_summary(empty_summary)
        return 0

    batches = build_batches(
        candidate_diffs,
        max_patch_chars_per_file=int(review_cfg.get("max_patch_chars_per_file", 12000)),
        max_batch_chars=int(review_cfg.get("max_batch_chars", 36000)),
    )

    custom_instructions = str(review_cfg.get("custom_instructions") or "")
    if trigger.extra_focus:
        custom_instructions = (
            custom_instructions.rstrip()
            + f"\n\n【本次触发者特别要求重点关注】：{trigger.extra_focus}"
        ).strip()

    system_prompt = build_system_prompt(
        language=str(review_cfg.get("language") or "简体中文"),
        custom_instructions=custom_instructions,
    )
    pr_meta = {
        "number": trigger.pr_number,
        "title": pr.get("title") or "",
        "body": pr.get("body") or "",
        "head_ref": (pr.get("head") or {}).get("ref") or "",
        "base_ref": (pr.get("base") or {}).get("ref") or "",
    }

    llm = LLMClient(llm_cfg)
    walkthroughs: list[str] = []
    file_summaries: list[dict[str, str]] = []
    raw_issues: list[dict[str, Any]] = []

    for idx, batch in enumerate(batches, start=1):
        print(
            f"[INFO] 正在调用 {llm_cfg.provider} ({llm_cfg.model}) 审查第 {idx}/{len(batches)} 批文件（共 {len(batch)} 个文件）..."
        )
        user_prompt = build_user_prompt(
            pr_meta=pr_meta,
            batch_files=batch,
            review_scope_note=scope_label,
            batch_index=idx,
            total_batches=len(batches),
        )
        result = llm.review_json(system_prompt=system_prompt, user_prompt=user_prompt)
        wt = result.get("walkthrough")
        if isinstance(wt, str) and wt.strip():
            walkthroughs.append(wt.strip())
        fs_list = result.get("file_summaries")
        if isinstance(fs_list, list):
            file_summaries.extend(x for x in fs_list if isinstance(x, dict))
        issues_list = result.get("issues")
        if isinstance(issues_list, list):
            raw_issues.extend(x for x in issues_list if isinstance(x, dict))

    # Filter by minimum severity, deduplicate, and sort highest severity first
    min_sev_name = str(review_cfg.get("min_severity") or "suggestion").lower()
    min_rank = SEVERITY_RANK.get(min_sev_name, 2)
    existing_inline = collect_existing_inline_signatures(
        gh.list_review_comments(trigger.pr_number)
    )

    filtered_issues: list[dict[str, Any]] = []
    seen_in_run: set[tuple[str, int, str]] = set()

    for issue in raw_issues:
        sev = str(issue.get("severity") or "suggestion").lower()
        rank = SEVERITY_RANK.get(sev, 2)
        if rank < min_rank:
            continue
        path = str(issue.get("path") or "").strip()
        try:
            line = int(issue.get("line") or 0)
        except (TypeError, ValueError):
            line = 0
        title = str(issue.get("title") or "").strip()
        sig = (path, line, title.lower())
        if sig in seen_in_run:
            continue
        if (path, line) in existing_inline and not trigger.is_manual_command:
            continue
        seen_in_run.add(sig)
        filtered_issues.append(issue)

    filtered_issues.sort(
        key=lambda x: SEVERITY_RANK.get(str(x.get("severity") or "").lower(), 0),
        reverse=True,
    )

    max_inline = int(review_cfg.get("max_inline_comments", 15))
    inline_payloads: list[dict[str, Any]] = []
    inline_issues: list[dict[str, Any]] = []
    fallback_issues: list[tuple[dict[str, Any], str]] = []

    for issue in filtered_issues:
        path = str(issue.get("path") or "").strip()
        try:
            line = int(issue.get("line") or 0)
        except (TypeError, ValueError):
            line = 0
        raw_start = issue.get("start_line")
        start_line: int | None = None
        if raw_start is not None and str(raw_start).strip().isdigit():
            start_line = int(raw_start)

        has_suggestion = bool(
            isinstance(issue.get("suggestion"), str) and issue["suggestion"].strip()
        )

        if len(inline_payloads) >= max_inline:
            fallback_issues.append((issue, f"超出单次行内评论上限 ({max_inline} 条)，已收拢至摘要"))
            continue

        is_valid, norm_start, norm_end, reason = validate_inline_comment_target(
            pr_file_diff=pr_diff_map.get(path),
            line=line,
            start_line=start_line,
            has_suggestion=has_suggestion,
        )
        if not is_valid:
            fallback_issues.append((issue, reason))
            continue

        comment_body = (
            INLINE_MARKER + "\n" + format_inline_comment_body(issue, include_suggestion=True)
        )
        comment_obj: dict[str, Any] = {
            "path": path,
            "line": norm_end,
            "side": "RIGHT",
            "body": comment_body,
        }
        if norm_start is not None and norm_start < norm_end:
            comment_obj["start_line"] = norm_start
            comment_obj["start_side"] = "RIGHT"

        inline_payloads.append(comment_obj)
        inline_issues.append(issue)

    if not dry_run and inline_payloads:
        rejected = submit_inline_reviews_resilient(
            gh=gh,
            pr_number=trigger.pr_number,
            head_sha=head_sha,
            scope_label=scope_label,
            review_comments_payload=inline_payloads,
            corresponding_issues=inline_issues,
        )
        if rejected:
            rejected_ids = {id(item[0]) for item in rejected}
            inline_issues = [x for x in inline_issues if id(x) not in rejected_ids]
            fallback_issues.extend(rejected)

    summary_markdown = format_sticky_summary(
        head_sha=head_sha,
        llm_cfg=llm_cfg,
        scope_label=scope_label,
        reviewed_count=len(candidate_diffs),
        ignored_count=ignored_count,
        walkthroughs=walkthroughs,
        file_summaries=file_summaries,
        inline_issues=inline_issues,
        fallback_issues=fallback_issues,
    )

    if dry_run:
        print("\n===== [DRY-RUN] 生成的 PR 摘要评论 =====\n")
        print(summary_markdown)
        print(f"\n===== [DRY-RUN] 待发送行内评论数: {len(inline_payloads)} =====")
        for p in inline_payloads:
            print(json.dumps(p, ensure_ascii=False, indent=2))
    else:
        gh.upsert_issue_comment(trigger.pr_number, summary_markdown, sticky_comment_id)
        if trigger.trigger_comment_id:
            gh.add_issue_comment_reaction(trigger.trigger_comment_id, "rocket")

    write_step_summary(summary_markdown)
    print(
        f"[INFO] PR #{trigger.pr_number} 审查完成！行内评论: {len(inline_issues)} 条，摘要补充: {len(fallback_issues)} 条。"
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AI GitHub Pull Request Reviewer")
    parser.add_argument(
        "--config",
        default=str(SCRIPT_DIR / "config.toml"),
        help="TOML 配置文件路径 (默认: .github/ai-reviewer/config.toml)",
    )
    parser.add_argument("--repo", default="", help="手动指定 owner/repo（本地调试用）")
    parser.add_argument("--pr", type=int, default=0, help="手动指定 PR 编号（本地调试用）")
    parser.add_argument(
        "--mode",
        choices=["auto", "full", "incremental"],
        default="auto",
        help="审查模式（默认 auto）",
    )
    parser.add_argument("--focus", default="", help="附加重点审查提示")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅打印生成的审查摘要与行内评论 JSON，不写入 GitHub",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    config = load_config(Path(args.config))

    if args.repo and args.pr > 0:
        trigger: TriggerContext | None = TriggerContext(
            repo=args.repo,
            pr_number=args.pr,
            mode=args.mode,
            is_manual_command=(args.mode != "auto"),
            extra_focus=args.focus,
        )
    else:
        trigger = resolve_trigger_from_event(config)

    if trigger is None:
        return 0

    github_token = (os.environ.get("GITHUB_TOKEN") or "").strip()
    if not github_token:
        print("[ERROR] 缺少 GITHUB_TOKEN 环境变量。", file=sys.stderr)
        return 1

    llm_cfg = resolve_llm_config(config["provider"])
    if llm_cfg is None:
        print(
            "[WARN] 未检测到 GEMINI_API_KEY 或 OPENAI_API_KEY（常见于外部 Fork 仓库发起的 PR，GitHub 默认不注入 Secrets）。"
            "维护者确认代码安全后可在 PR 评论区回复 /review 手动触发审查。"
        )
        return 0

    api_url = (os.environ.get("GITHUB_API_URL") or "https://api.github.com").strip()
    gh = GitHubClient(token=github_token, repo=trigger.repo, api_url=api_url)

    try:
        return run_review(
            trigger=trigger,
            config=config,
            gh=gh,
            llm_cfg=llm_cfg,
            dry_run=args.dry_run,
        )
    except (GitHubAPIError, LLMError) as exc:
        print(f"[ERROR] AI PR 审查执行失败: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""AI Pull Request Reviewer — Poteto Pyramid deterministic guardrails + adversarial LLM review."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib
from typing import Any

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
from guardrails import GuardrailReport, run_deterministic_guardrails  # noqa: E402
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

# Vague non-evidence filler phrases rejected by Poteto's "No Proof, No Comment" discipline
VAGUE_REPRO_PATTERNS = re.compile(
    r"^(?:无|暂无|不适用|n/?a|none|null|可能会?|建议考虑|为了更|提高可读性)\s*$",
    re.IGNORECASE,
)


@dataclass
class TriggerContext:
    """Normalized execution trigger parsed from GitHub Actions event or CLI flags."""

    repo: str
    pr_number: int
    mode: str  # "auto" | "full" | "incremental"
    event_name: str = "cli"
    is_manual_command: bool = False
    trigger_comment_id: int | None = None
    extra_focus: str = ""


def default_config() -> dict[str, Any]:
    return {
        "provider": {
            "name": "auto",
            "gemini_model": "gemini-2.5-pro",
            "openai_model": "gpt-4.1",
            "temperature": 0.15,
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
            "require_reproduction_evidence": True,
            "review_draft_prs": False,
            "allowed_trigger_associations": ["OWNER", "MEMBER", "COLLABORATOR"],
            "ignore_patterns": ["*.lock", "package-lock.json", "pnpm-lock.yaml", "yarn.lock", "go.sum"],
            "custom_instructions": "",
        },
        "guardrails": {
            "enable_builtin_rules": True,
            "flag_unrequested_markdown": True,
            "narrow_pr_max_lines": 400,
            "narrow_pr_max_files": 10,
            "verify_command": "",
            "verify_timeout_seconds": 90,
            "disabled_rule_ids": [],
            "forbidden_patterns": [],
        },
    }


def merge_toml_dict(
    base: dict[str, Any],
    override: dict[str, Any],
    *,
    allow_verify_command: bool = False,
) -> dict[str, Any]:
    """Deep-merge parsed TOML override into base config safely."""
    for section in ("provider", "review", "guardrails"):
        sec_override = override.get(section)
        if not isinstance(sec_override, dict):
            continue
        for key, val in sec_override.items():
            if section == "guardrails" and key == "verify_command" and not allow_verify_command:
                # Security: never allow remote repo TOML to inject shell verify_command
                continue
            if (
                section == "guardrails"
                and key == "forbidden_patterns"
                and isinstance(val, list)
            ):
                existing = list(base["guardrails"].get("forbidden_patterns") or [])
                existing.extend(x for x in val if isinstance(x, dict))
                base["guardrails"]["forbidden_patterns"] = existing
            elif (
                section == "review"
                and key == "ignore_patterns"
                and isinstance(val, list)
                and override.get("review", {}).get("append_ignore_patterns", True)
            ):
                merged = list(dict.fromkeys([*(base["review"].get("ignore_patterns") or []), *val]))
                base["review"]["ignore_patterns"] = merged
            else:
                base[section][key] = val
    return base


def load_config(config_path: Path, repo_override_path: Path | None = None) -> dict[str, Any]:
    """Load base TOML configuration and optionally merge local caller override file."""
    cfg = default_config()
    if config_path.is_file():
        with config_path.open("rb") as fh:
            merge_toml_dict(cfg, tomllib.load(fh), allow_verify_command=True)

    if (
        repo_override_path
        and repo_override_path.is_file()
        and repo_override_path.resolve() != config_path.resolve()
    ):
        with repo_override_path.open("rb") as fh:
            merge_toml_dict(cfg, tomllib.load(fh), allow_verify_command=False)

    return cfg


def parse_slash_command(comment_body: str) -> tuple[bool, str, str]:
    """Parse `/review [full|inc] [focus note]` from the first non-empty line of a comment."""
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
        return TriggerContext(
            repo=repo, pr_number=pr_number, mode="auto", event_name=event_name
        )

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
            event_name=event_name,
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
            event_name=event_name,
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


def has_concrete_evidence(issue: dict[str, Any], require_evidence: bool) -> bool:
    """Enforce Poteto's 'No Proof, No Comment' rule on LLM-generated issues."""
    if issue.get("is_deterministic"):
        return True
    if not require_evidence:
        return True
    sev = str(issue.get("severity") or "").lower()
    repro = str(issue.get("reproduction") or "").strip()
    evidence = str(issue.get("evidence") or "").strip()
    # Accept legacy `body` if non-trivial and critical, otherwise require concrete reproduction
    if sev == "critical" and (repro or evidence or str(issue.get("body") or "").strip()):
        return True
    if len(repro) < 6 or VAGUE_REPRO_PATTERNS.match(repro):
        return False
    return True


def run_optional_verify_command(command: str, timeout_seconds: int) -> tuple[bool | None, str]:
    """Execute optional deterministic verification command (e.g., `go vet ./...` or `pytest -q`)."""
    cmd = command.strip()
    if not cmd:
        return None, ""
    print(f"[INFO] 正在执行确定性验证命令: {cmd!r} (timeout={timeout_seconds}s)...")
    try:
        proc = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        if len(combined) > 1500:
            combined = combined[-1500:]
        if proc.returncode == 0:
            return True, f"✅ 命令 `{cmd}` 通过 (exit 0)"
        return (
            False,
            f"❌ 命令 `{cmd}` 失败 (exit {proc.returncode}):\n```\n{combined}\n```",
        )
    except subprocess.TimeoutExpired:
        return False, f"⏱️ 命令 `{cmd}` 超时 ({timeout_seconds}s)"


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
    llm_cfg: LLMConfig | None,
    llm_executed: bool,
    scope_label: str,
    reviewed_count: int,
    ignored_count: int,
    guardrail_report: GuardrailReport,
    verify_cmd_status: tuple[bool | None, str],
    intent_restatements: list[str],
    file_summaries: list[dict[str, str]],
    unverified_gaps: list[str],
    inline_issues: list[dict[str, Any]],
    fallback_issues: list[tuple[dict[str, Any], str]],
) -> str:
    """Render the sticky PR summary comment with Poteto Verification Matrix & SHA state."""
    # Only advance `last_reviewed_sha` when LLM ran (or when there were 0 reviewable files)
    meta_payload: dict[str, Any] = {}
    if llm_executed or reviewed_count == 0:
        meta_payload["last_reviewed_sha"] = head_sha
    meta_json = json.dumps(meta_payload, ensure_ascii=False)
    short_sha = head_sha[:7]

    model_label = (
        f"`{llm_cfg.provider} / {llm_cfg.model}`"
        if llm_cfg is not None
        else "`仅确定性护栏 (未配置 LLM API Key)`"
    )

    counts = {"critical": 0, "warning": 0, "suggestion": 0, "nitpick": 0}
    det_count = 0
    for item in inline_issues + [fb[0] for fb in fallback_issues]:
        sev = str(item.get("severity", "suggestion")).lower()
        counts[sev if sev in counts else "suggestion"] += 1
        if item.get("is_deterministic"):
            det_count += 1
    total_issues = sum(counts.values())

    lines: list[str] = [
        f"<!-- ai-pr-reviewer-meta: {meta_json} -->",
        "## 🤖 AI PR 对抗式代码审查报告",
        "",
        (
            f"> **引擎**: {model_label} ｜ "
            f"**范围**: {scope_label} ｜ "
            f"**提交**: `{short_sha}` ｜ "
            f"**审查文件**: `{reviewed_count}` 个"
            + (f"（已过滤 `{ignored_count}` 个生成/锁定文件）" if ignored_count else "")
        ),
        "",
    ]

    if intent_restatements:
        lines.append("### 🎯 变更意图复述（行为契约）")
        for ir in intent_restatements:
            if ir.strip():
                lines.append(ir.strip())
        lines.append("")

    # --- Poteto Verification & Evidence Matrix ---
    lines.append("### 🏛️ Poteto 实证验收面板（信任倒金字塔）")
    lines.append("")
    lines.append("| 防线层级 | 检查项 | 实证结果 |")
    lines.append("| :--- | :--- | :--- |")
    lines.append(f"| **L1 架构切片** | 垂直切片规模（Narrow PR） | {guardrail_report.slice_grade} |")

    det_status = (
        "✅ 零违规通过"
        if det_count == 0 and not guardrail_report.unrequested_markdown_files
        else f"🛡️ 拦截 **{det_count}** 处静态反模式"
        + (
            f" · 发现 **{len(guardrail_report.unrequested_markdown_files)}** 个疑似冗余总结 Markdown"
            if guardrail_report.unrequested_markdown_files
            else ""
        )
    )
    lines.append(f"| **L2 静态护栏** | 零 Token 反模式 / 妥协补丁扫描 | {det_status} |")

    if guardrail_report.source_files_changed > 0:
        test_status = (
            f"✅ 同步变更 `{guardrail_report.test_files_changed}` 个测试文件"
            if guardrail_report.has_test_cochange
            else "⚠️ **未验证**（修改了业务源码，但未包含新增/更新测试文件）"
        )
    else:
        test_status = "➖ 本次未涉及核心业务源码变更"
    lines.append(f"| **L2 测试协同** | 自动化测试同步覆盖 | {test_status} |")

    v_ok, v_msg = verify_cmd_status
    if v_ok is not None:
        v_short = "✅ 编译/自检命令通过" if v_ok else "❌ 编译/自检命令失败（详见下方）"
        lines.append(f"| **L3 运行实证** | 仓库确定性校验命令 | {v_short} |")

    llm_row_status = (
        f"✅ 已完成负面路径对抗推演（实锤问题 **{total_issues - det_count}** 项）"
        if llm_executed
        else "⏸️ 待激活（配置 `OPENAI_API_KEY` 或 `GEMINI_API_KEY` 后自动启用）"
    )
    lines.append(f"| **L4 对抗审查** | 独立上下文破绽推演（无实锤全删） | {llm_row_status} |")
    lines.append("")

    if guardrail_report.slice_warning:
        lines.append(f"> ⚠️ **切片过宽预警**：{guardrail_report.slice_warning}")
        lines.append("")

    if guardrail_report.unrequested_markdown_files:
        md_list = ", ".join(f"`{m}`" for m in guardrail_report.unrequested_markdown_files)
        lines.append(
            f"> 🧹 **反垃圾文档提醒**：检测到新增总结类文档 {md_list}。根据 Poteto 工程纪律，请勿将临时调试/解释性小作文合入主干，避免污染后续 Agent 上下文。"
        )
        lines.append("")

    if v_ok is False and v_msg:
        lines.append(v_msg)
        lines.append("")

    if file_summaries:
        lines.append("<details>")
        lines.append(f"<summary>📂 <b>文件行为改动清单（共 {len(file_summaries)} 个文件）</b></summary>")
        lines.append("")
        lines.append("| 文件路径 | 行为变更事实 |")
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

    # Explicitly surface unverified gaps ("写明未验证比编一个已通过强一百倍")
    dedup_gaps = list(dict.fromkeys(g.strip() for g in unverified_gaps if g and g.strip()))
    if not guardrail_report.has_test_cochange and guardrail_report.source_files_changed > 0:
        auto_gap = "本次业务代码变更未附带单测/集成测试变更，建议人工按「冷启动 → 空态 → 错误态 → 权限边界」实跑一遍真实路径。"
        if auto_gap not in dedup_gaps:
            dedup_gaps.insert(0, auto_gap)

    if dedup_gaps:
        lines.append("### 🧪 明确未验证盲区（需人工或运行时实证确认）")
        for gap in dedup_gaps[:6]:
            lines.append(f"- [ ] {gap}")
        lines.append("")

    lines.append("### 🔍 缺陷与硬化结论")
    if total_issues == 0:
        if llm_executed:
            lines.append("✅ **未发现可复现的逻辑破绽、安全越权或反模式补丁（零发现为合法高信任结论）。**")
        else:
            lines.append(
                "✅ **确定性静态护栏全部通过。** 如需启用大模型对抗式深度审查，请在仓库 `Settings -> Secrets and variables -> Actions` 中配置 `OPENAI_API_KEY`（及可选 `OPENAI_BASE_URL` / `OPENAI_MODEL`）或 `GEMINI_API_KEY`。"
            )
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
            f"共定位 **{total_issues}** 项实锤问题（{' · '.join(summary_parts)}），"
            f"其中 **{len(inline_issues)}** 项已精准挂载至对应代码行（支持一键 Commit Suggestion）。"
        )
    lines.append("")

    if fallback_issues:
        lines.append("<details open>")
        lines.append(
            f"<summary>📌 <b>补充实锤问题（共 {len(fallback_issues)} 项未直接挂载到 Diff 行）</b></summary>"
        )
        lines.append("")
        for issue, reason in fallback_issues:
            sev = str(issue.get("severity", "suggestion")).lower()
            badge = SEVERITY_BADGE.get(sev, SEVERITY_BADGE["suggestion"])
            cat = CATEGORY_LABEL.get(
                str(issue.get("category", "maintainability")).lower(), "架构与硬化"
            )
            path = issue.get("path") or "未知文件"
            line_no = issue.get("line")
            start_no = issue.get("start_line")
            loc = (
                f"`{path}:L{start_no}-L{line_no}`"
                if start_no and start_no != line_no
                else (f"`{path}:L{line_no}`" if line_no else f"`{path}`")
            )
            title = str(issue.get("title") or "代码缺陷").strip()
            phenomenon = str(issue.get("phenomenon") or issue.get("body") or "").strip()
            repro = str(issue.get("reproduction") or "").strip()
            hardening = str(issue.get("hardening") or "").strip()
            lines.append(f"#### {badge} · `{cat}` — {title}")
            lines.append(f"- **位置**: {loc} _（{reason}）_")
            if phenomenon:
                lines.append(f"- **现象与影响**: {phenomenon}")
            if repro:
                lines.append(f"- **触发条件**: {repro}")
            if hardening and hardening.lower() != "null":
                lines.append(f"- **硬化沉淀 (`/correct`)**: {hardening}")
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
            "> 💡 **Poteto 审查指令**：新提交自动触发**增量审查**；评论 `/review`（全量对抗重审）、`/review inc`（增量审查）或 `/review <指定怀疑点>` 按需触发。若某类错误重复出现，请将其写入 `.github/ai-reviewer.toml` 的 `[[guardrails.forbidden_patterns]]` 焊死为机器护栏。",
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
    """Submit inline review comments in one batch, falling back to per-comment retry on HTTP 422."""
    if not review_comments_payload:
        return []

    review_header = (
        f"🤖 **AI 对抗式行内审查**（{scope_label} · `{head_sha[:7]}`）"
        f"— 共 **{len(review_comments_payload)}** 条附带实锤与修复建议的代码批注："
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


def maybe_load_remote_repo_config(
    gh: GitHubClient,
    config: dict[str, Any],
    base_ref: str,
    head_sha: str,
    is_fork_pr: bool,
    local_override_loaded: bool,
) -> None:
    """Fetch `.github/ai-reviewer.toml` via API (from head on internal PRs, base on fork PRs)."""
    if local_override_loaded or not hasattr(gh, "get_file_text"):
        return
    refs_to_try = [base_ref] if is_fork_pr else [r for r in (head_sha, base_ref) if r]
    for ref in refs_to_try:
        try:
            remote_toml = gh.get_file_text(".github/ai-reviewer.toml", ref=ref or None)
            if remote_toml:
                parsed = tomllib.loads(remote_toml)
                merge_toml_dict(config, parsed, allow_verify_command=False)
                print(
                    f"[INFO] 已通过 GitHub API 加载仓库专属配置 .github/ai-reviewer.toml (ref={ref[:7] if len(ref) == 40 else ref})"
                )
                return
        except Exception as exc:
            print(f"[WARN] 读取远端 .github/ai-reviewer.toml (ref={ref}) 失败: {exc}")


def run_review(
    trigger: TriggerContext,
    config: dict[str, Any],
    gh: GitHubClient,
    llm_cfg: LLMConfig | None,
    dry_run: bool = False,
    local_override_loaded: bool = False,
) -> int:
    """Execute the Poteto deterministic guardrails + full/incremental adversarial LLM review."""
    if trigger.trigger_comment_id and not dry_run:
        gh.add_issue_comment_reaction(trigger.trigger_comment_id, "eyes")

    pr = gh.get_pull_request(trigger.pr_number)
    if pr.get("draft") and not trigger.is_manual_command:
        if not config["review"].get("review_draft_prs", False):
            print(
                f"[INFO] PR #{trigger.pr_number} 当前为草稿状态 (Draft)，跳过自动审查（可评论 /review 手动触发）。"
            )
            return 0

    head_obj = pr.get("head") or {}
    base_obj = pr.get("base") or {}
    head_sha = str(head_obj.get("sha") or "")
    base_sha = str(base_obj.get("sha") or "")
    base_ref = str(base_obj.get("ref") or "")
    head_repo_full = str((head_obj.get("repo") or {}).get("full_name") or trigger.repo)
    is_fork_pr = head_repo_full.lower() != trigger.repo.lower()

    if not head_sha:
        raise RuntimeError(f"无法获取 PR #{trigger.pr_number} 的 head SHA。")

    # Load repo-specific `.github/ai-reviewer.toml` via API when running without local checkout
    maybe_load_remote_repo_config(
        gh=gh,
        config=config,
        base_ref=base_ref,
        head_sha=head_sha,
        is_fork_pr=is_fork_pr,
        local_override_loaded=local_override_loaded,
    )
    # Re-resolve LLM config in case `.github/ai-reviewer.toml` overrode model names
    resolved_llm = resolve_llm_config(config["provider"]) if llm_cfg is None else llm_cfg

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

    # Fetch authoritative full PR diff map
    pr_raw_files = gh.list_pull_request_files(trigger.pr_number)
    pr_diff_map: dict[str, ParsedFileDiff] = {}
    all_pr_parsed: list[ParsedFileDiff] = []
    for rf in pr_raw_files:
        fname = rf.get("filename") or ""
        if fname:
            pdiff = parse_patch(
                filename=fname,
                patch=rf.get("patch"),
                status=rf.get("status", "modified"),
                previous_filename=rf.get("previous_filename"),
                additions=int(rf.get("additions") or 0),
                deletions=int(rf.get("deletions") or 0),
            )
            pr_diff_map[fname] = pdiff
            all_pr_parsed.append(pdiff)

    # Determine incremental vs full target set
    target_raw_files = pr_raw_files
    scope_label = f"全量审查 (`{base_sha[:7]}` → `{head_sha[:7]}`)"

    if trigger.mode in ("auto", "incremental") and last_reviewed_sha and last_reviewed_sha != head_sha:
        try:
            comp = gh.compare_commits(last_reviewed_sha, head_sha)
            comp_status = str(comp.get("status") or "")
            comp_files = comp.get("files") or []
            if comp_status == "identical":
                print(f"[INFO] {last_reviewed_sha[:7]}..{head_sha[:7]} 无代码变更，跳过。")
                return 0
            if comp_status == "ahead" and comp_files:
                target_raw_files = comp_files
                scope_label = f"增量审查 (`{last_reviewed_sha[:7]}` → `{head_sha[:7]}`)"
                print(
                    f"[INFO] 启用增量审查: {last_reviewed_sha[:7]} -> {head_sha[:7]} (变更文件数: {len(comp_files)})"
                )
            else:
                scope_label = f"全量审查（检测到 Rebase / Force Push，`{base_sha[:7]}` → `{head_sha[:7]}`）"
                print(f"[INFO] Compare 状态为 {comp_status!r}，自动回退为全量 PR 审查。")
        except GitHubAPIError as exc:
            scope_label = f"全量审查（历史提交已重写，`{base_sha[:7]}` → `{head_sha[:7]}`）"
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

    # --- Stage 1: Poteto Layer 1-2 Zero-Token Deterministic Guardrails ---
    # Slice metrics & test co-change inspect the full PR; pattern checks inspect current target diffs
    full_pr_guardrails = run_deterministic_guardrails(all_pr_parsed, config.get("guardrails"))
    target_guardrails = run_deterministic_guardrails(candidate_diffs, config.get("guardrails"))
    guardrail_report = GuardrailReport(
        total_additions=full_pr_guardrails.total_additions,
        total_deletions=full_pr_guardrails.total_deletions,
        source_files_changed=full_pr_guardrails.source_files_changed,
        test_files_changed=full_pr_guardrails.test_files_changed,
        slice_grade=full_pr_guardrails.slice_grade,
        slice_warning=full_pr_guardrails.slice_warning,
        unrequested_markdown_files=full_pr_guardrails.unrequested_markdown_files,
        deterministic_issues=target_guardrails.deterministic_issues,
    )

    # Optional deterministic verification command (trusted workflow env / base config only)
    verify_cmd = (
        os.environ.get("VERIFY_COMMAND")
        or config.get("guardrails", {}).get("verify_command")
        or ""
    ).strip()
    verify_timeout = int(config.get("guardrails", {}).get("verify_timeout_seconds", 90))
    verify_status = (
        run_optional_verify_command(verify_cmd, verify_timeout)
        if (verify_cmd and not is_fork_pr)
        else (None, "")
    )

    # On untrusted external fork PRs triggered by `pull_request`, GITHUB_TOKEN is read-only:
    # write deterministic report to Actions Step Summary and exit cleanly without 403.
    if is_fork_pr and trigger.event_name == "pull_request" and resolved_llm is None:
        print(
            "[INFO] 检测到外部 Fork PR（GitHub 默认隐藏 Secrets 且 Token 只读），仅输出确定性护栏报告至 Step Summary；"
            "维护者确认代码安全后可在 PR 评论区回复 /review 触发完整审查。"
        )
        fork_summary = format_sticky_summary(
            head_sha=head_sha,
            llm_cfg=None,
            llm_executed=False,
            scope_label=scope_label,
            reviewed_count=len(candidate_diffs),
            ignored_count=ignored_count,
            guardrail_report=guardrail_report,
            verify_cmd_status=verify_status,
            intent_restatements=[],
            file_summaries=[],
            unverified_gaps=[],
            inline_issues=[],
            fallback_issues=[(x, "Fork PR 只读模式预览") for x in guardrail_report.deterministic_issues],
        )
        write_step_summary(fork_summary)
        return 0

    if len(candidate_diffs) > max_files:
        print(
            f"[INFO] 待审查文件数 ({len(candidate_diffs)}) 超过上限 ({max_files})，仅送审前 {max_files} 个文件。"
        )
        ignored_count += len(candidate_diffs) - max_files
        candidate_diffs = candidate_diffs[:max_files]

    intent_restatements: list[str] = []
    file_summaries: list[dict[str, str]] = []
    unverified_gaps: list[str] = []
    raw_issues: list[dict[str, Any]] = list(guardrail_report.deterministic_issues)
    llm_executed = False

    # --- Stage 2: Adversarial LLM Review (when API key is configured & files exist) ---
    if candidate_diffs and resolved_llm is not None:
        batches = build_batches(
            candidate_diffs,
            max_patch_chars_per_file=int(review_cfg.get("max_patch_chars_per_file", 12000)),
            max_batch_chars=int(review_cfg.get("max_batch_chars", 36000)),
        )

        custom_instructions = str(review_cfg.get("custom_instructions") or "")
        if trigger.extra_focus:
            custom_instructions = (
                custom_instructions.rstrip()
                + f"\n\n【本次触发者特别指定怀疑点与审查重心】：{trigger.extra_focus}"
            ).strip()

        system_prompt = build_system_prompt(
            language=str(review_cfg.get("language") or "简体中文"),
            custom_instructions=custom_instructions,
        )
        pr_meta = {
            "number": trigger.pr_number,
            "title": pr.get("title") or "",
            "body": pr.get("body") or "",
            "head_ref": head_obj.get("ref") or "",
            "base_ref": base_ref,
        }

        llm = LLMClient(resolved_llm)
        for idx, batch in enumerate(batches, start=1):
            print(
                f"[INFO] 正在调用 {resolved_llm.provider} ({resolved_llm.model}) 对抗式审查第 {idx}/{len(batches)} 批文件（共 {len(batch)} 个文件）..."
            )
            user_prompt = build_user_prompt(
                pr_meta=pr_meta,
                batch_files=batch,
                review_scope_note=scope_label,
                batch_index=idx,
                total_batches=len(batches),
                deterministic_hits=guardrail_report.deterministic_issues,
                verify_cmd_summary=verify_status[1],
            )
            result = llm.review_json(system_prompt=system_prompt, user_prompt=user_prompt)
            ir = result.get("intent_restatement") or result.get("walkthrough")
            if isinstance(ir, str) and ir.strip():
                intent_restatements.append(ir.strip())
            fs_list = result.get("file_summaries")
            if isinstance(fs_list, list):
                file_summaries.extend(x for x in fs_list if isinstance(x, dict))
            gaps_list = result.get("unverified_gaps")
            if isinstance(gaps_list, list):
                unverified_gaps.extend(str(g) for g in gaps_list if isinstance(g, str))
            issues_list = result.get("issues")
            if isinstance(issues_list, list):
                raw_issues.extend(x for x in issues_list if isinstance(x, dict))
        llm_executed = True
    elif not candidate_diffs:
        intent_restatements.append("本次变更仅包含删除文件、二进制资源或被忽略的锁定/生成文件。")

    # --- Stage 3: Evidence Gate, Severity Filter & Line Range Validation ---
    min_sev_name = str(review_cfg.get("min_severity") or "suggestion").lower()
    min_rank = SEVERITY_RANK.get(min_sev_name, 2)
    require_evidence = bool(review_cfg.get("require_reproduction_evidence", True))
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
        if not has_concrete_evidence(issue, require_evidence=require_evidence):
            print(
                f"[INFO] 实证门禁已剔除无具体触发路径的臆测建议: {issue.get('path')}:L{issue.get('line')} - {issue.get('title')}"
            )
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

    # Sort: deterministic critical/warning & highest severity first
    filtered_issues.sort(
        key=lambda x: (
            SEVERITY_RANK.get(str(x.get("severity") or "").lower(), 0),
            1 if x.get("is_deterministic") else 0,
        ),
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
        llm_cfg=resolved_llm,
        llm_executed=llm_executed,
        scope_label=scope_label,
        reviewed_count=len(candidate_diffs),
        ignored_count=ignored_count,
        guardrail_report=guardrail_report,
        verify_cmd_status=verify_status,
        intent_restatements=intent_restatements,
        file_summaries=file_summaries,
        unverified_gaps=unverified_gaps,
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
    parser = argparse.ArgumentParser(description="AI GitHub Pull Request Reviewer (Poteto Edition)")
    parser.add_argument(
        "--config",
        default=str(SCRIPT_DIR / "config.toml"),
        help="基础 TOML 配置文件路径",
    )
    parser.add_argument(
        "--repo-config",
        default=".github/ai-reviewer.toml",
        help="业务仓库覆盖配置文件路径（若本地不存在则自动通过 GitHub API 按需读取）",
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
    base_cfg_path = Path(args.config)
    repo_cfg_path = Path(args.repo_config) if args.repo_config else None
    local_override_exists = bool(
        repo_cfg_path
        and repo_cfg_path.is_file()
        and repo_cfg_path.resolve() != base_cfg_path.resolve()
    )
    config = load_config(base_cfg_path, repo_cfg_path)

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
            "[INFO] 当前未检测到 GEMINI_API_KEY 或 OPENAI_API_KEY，将先执行零 Token 确定性静态护栏检查（Poteto Layer 1-2）。"
        )

    api_url = (os.environ.get("GITHUB_API_URL") or "https://api.github.com").strip()
    gh = GitHubClient(token=github_token, repo=trigger.repo, api_url=api_url)

    try:
        return run_review(
            trigger=trigger,
            config=config,
            gh=gh,
            llm_cfg=llm_cfg,
            dry_run=args.dry_run,
            local_override_loaded=local_override_exists,
        )
    except (GitHubAPIError, LLMError) as exc:
        print(f"[ERROR] AI PR 审查执行失败: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

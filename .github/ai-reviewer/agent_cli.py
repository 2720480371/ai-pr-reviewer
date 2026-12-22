#!/usr/bin/env python3
"""Antigravity Cloud Agent Native PR Review CLI (`scan` / `prepare` / `publish`).

Follows Lauren Tan (@poteto)'s Custom CLI & Deterministic Harness discipline:
- Wraps multi-repo PR polling, incremental SHA tracking, `.github/ai-reviewer.toml`
  loading, Layer 1-2 deterministic guardrails, Evidence Gate, and Hunk Line Validation
  into a deterministic CLI powered by `gh api` (no external LLM API key or CI runner needed).
- Lets Antigravity itself (Gemini Carbon) act as the independent adversarial reviewer.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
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
from github_client import GitHubAPIError  # noqa: E402
from guardrails import GuardrailReport, run_deterministic_guardrails  # noqa: E402
from llm_client import LLMConfig  # noqa: E402
from prompts import (  # noqa: E402
    SEVERITY_RANK,
    format_inline_comment_body,
)
from reviewer import (  # noqa: E402
    INLINE_MARKER,
    collect_existing_inline_signatures,
    find_existing_sticky_comment,
    format_sticky_summary,
    has_concrete_evidence,
    load_config,
    merge_toml_dict,
    parse_slash_command,
    submit_inline_reviews_resilient,
)

DEFAULT_WATCHED_REPOS = [
    "2720480371/Newapi",
    "2720480371/fuhua-sub2api",
    "2720480371/sub2api-custom",
    "2720480371/0809hub",
    "2720480371/nanoMuse",
]


class GHCLIClient:
    """GitHub API client backed directly by the pre-authenticated `gh api` CLI."""

    def __init__(self, repo: str) -> None:
        self.repo = repo.strip("/")

    def _gh_api(
        self,
        method: str,
        endpoint: str,
        payload: dict[str, Any] | None = None,
        paginate: bool = False,
    ) -> Any:
        cmd = ["gh", "api", "-X", method]
        if paginate:
            cmd.append("--paginate")
        cmd.append(endpoint.lstrip("/"))

        input_bytes = None
        if payload is not None:
            cmd.extend(["--input", "-"])
            input_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        proc = subprocess.run(cmd, input=input_bytes, capture_output=True, check=False)
        if proc.returncode != 0:
            stderr = proc.stderr.decode("utf-8", errors="replace").strip()
            stdout = proc.stdout.decode("utf-8", errors="replace").strip()
            code = 404 if "404" in stderr else (422 if "422" in stderr else (403 if "403" in stderr else 500))
            raise GitHubAPIError(code, f"{stderr} {stdout}".strip())

        raw = proc.stdout.decode("utf-8", errors="replace").strip()
        if not raw:
            return [] if paginate else {}
        return json.loads(raw)

    def list_open_pulls(self) -> list[dict[str, Any]]:
        data = self._gh_api("GET", f"repos/{self.repo}/pulls?state=open&per_page=30")
        return data if isinstance(data, list) else []

    def get_pull_request(self, pr_number: int) -> dict[str, Any]:
        return self._gh_api("GET", f"repos/{self.repo}/pulls/{pr_number}")

    def list_pull_request_files(self, pr_number: int) -> list[dict[str, Any]]:
        data = self._gh_api("GET", f"repos/{self.repo}/pulls/{pr_number}/files", paginate=True)
        return data if isinstance(data, list) else []

    def compare_commits(self, base_sha: str, head_sha: str) -> dict[str, Any]:
        return self._gh_api("GET", f"repos/{self.repo}/compare/{base_sha}...{head_sha}")

    def get_file_text(self, filepath: str, ref: str | None = None) -> str | None:
        clean = filepath.lstrip("/")
        endpoint = f"repos/{self.repo}/contents/{clean}"
        if ref:
            endpoint += f"?ref={ref}"
        try:
            data = self._gh_api("GET", endpoint)
        except GitHubAPIError as exc:
            if exc.status_code == 404:
                return None
            raise
        if not isinstance(data, dict) or data.get("encoding") != "base64":
            return None
        try:
            return base64.b64decode(str(data.get("content") or "")).decode("utf-8")
        except Exception:
            return None

    def list_issue_comments(self, pr_number: int) -> list[dict[str, Any]]:
        data = self._gh_api("GET", f"repos/{self.repo}/issues/{pr_number}/comments", paginate=True)
        return data if isinstance(data, list) else []

    def upsert_issue_comment(
        self, pr_number: int, body: str, comment_id: int | None = None
    ) -> dict[str, Any]:
        if comment_id is not None:
            return self._gh_api(
                "PATCH",
                f"repos/{self.repo}/issues/comments/{comment_id}",
                payload={"body": body},
            )
        return self._gh_api(
            "POST",
            f"repos/{self.repo}/issues/{pr_number}/comments",
            payload={"body": body},
        )

    def list_review_comments(self, pr_number: int) -> list[dict[str, Any]]:
        data = self._gh_api("GET", f"repos/{self.repo}/pulls/{pr_number}/comments", paginate=True)
        return data if isinstance(data, list) else []

    def create_review(
        self,
        pr_number: int,
        commit_id: str,
        body: str,
        comments: list[dict[str, Any]],
        event: str = "COMMENT",
    ) -> dict[str, Any]:
        return self._gh_api(
            "POST",
            f"repos/{self.repo}/pulls/{pr_number}/reviews",
            payload={
                "commit_id": commit_id,
                "event": event,
                "body": body,
                "comments": comments,
            },
        )

    def add_issue_comment_reaction(self, comment_id: int, reaction: str = "eyes") -> None:
        try:
            self._gh_api(
                "POST",
                f"repos/{self.repo}/issues/comments/{comment_id}/reactions",
                payload={"content": reaction},
            )
        except GitHubAPIError:
            pass


def _load_merged_repo_config(
    gh: GHCLIClient, base_ref: str, head_sha: str, is_fork_pr: bool
) -> dict[str, Any]:
    config = load_config(SCRIPT_DIR / "config.toml")
    refs = [base_ref] if is_fork_pr else [r for r in (head_sha, base_ref) if r]
    for ref in refs:
        try:
            raw_toml = gh.get_file_text(".github/ai-reviewer.toml", ref=ref)
            if raw_toml:
                merge_toml_dict(config, tomllib.loads(raw_toml), allow_verify_command=False)
                break
        except Exception:
            continue
    return config


def _detect_latest_slash_command(
    comments: list[dict[str, Any]],
    last_trigger_comment_id: int,
    allowed_associations: set[str],
) -> tuple[int | None, str, str]:
    """Find newest `/review` comment newer than `last_trigger_comment_id`."""
    for c in reversed(comments):
        cid = int(c.get("id") or 0)
        if cid <= last_trigger_comment_id:
            break
        matched, mode, focus = parse_slash_command(str(c.get("body") or ""))
        if not matched:
            continue
        assoc = str(c.get("author_association") or "NONE").upper()
        if allowed_associations and assoc not in allowed_associations:
            continue
        return cid, mode, focus
    return None, "", ""


BOT_LOGINS = {"dependabot[bot]", "renovate[bot]", "github-actions[bot]"}


def cmd_scan(
    repos: list[str],
    include_onboarding_branch: bool = False,
    include_bots: bool = False,
    updated_after: str = "",
) -> int:
    """Scan open PRs across watched repos and print pending work as JSON."""
    base_cfg = load_config(SCRIPT_DIR / "config.toml")
    allowed_assoc = {
        a.upper() for a in base_cfg["review"].get("allowed_trigger_associations", [])
    }
    pending: list[dict[str, Any]] = []
    skipped_historical_or_bot = 0
    errors: list[dict[str, str]] = []

    for repo in repos:
        gh = GHCLIClient(repo)
        try:
            pulls = gh.list_open_pulls()
        except GitHubAPIError as exc:
            errors.append({"repo": repo, "error": str(exc)})
            continue

        for pr in pulls:
            pr_num = int(pr["number"])
            head_sha = str((pr.get("head") or {}).get("sha") or "")
            head_ref = str((pr.get("head") or {}).get("ref") or "")
            is_draft = bool(pr.get("draft"))
            author_login = str((pr.get("user") or {}).get("login") or "").lower()
            author_type = str((pr.get("user") or {}).get("type") or "")
            is_bot_pr = author_type.lower() == "bot" or author_login in BOT_LOGINS
            updated_at = str(pr.get("updated_at") or "")

            comments = gh.list_issue_comments(pr_num)
            _, meta = find_existing_sticky_comment(comments)
            last_sha = str(meta.get("last_reviewed_sha") or "").strip()
            last_cid = int(meta.get("last_trigger_comment_id") or 0)

            # 1. Explicit `/review` slash command ALWAYS takes priority (even on older/bot/draft/onboarding PRs)
            trig_cid, cmd_mode, cmd_focus = _detect_latest_slash_command(
                comments, last_cid, allowed_assoc
            )
            if trig_cid is not None:
                pending.append(
                    {
                        "repo": repo,
                        "pr_number": pr_num,
                        "title": pr.get("title") or "",
                        "head_sha": head_sha,
                        "last_reviewed_sha": last_sha,
                        "mode": cmd_mode,
                        "reason": f"manual /review comment #{trig_cid}",
                        "trigger_comment_id": trig_cid,
                        "extra_focus": cmd_focus,
                    }
                )
                continue

            # 2. Skip onboarding branch, Draft PRs, Bot dependency bumps, and pre-deployment historical PRs
            if not include_onboarding_branch and head_ref == "ci/poteto-ai-pr-review":
                continue
            if is_draft and not base_cfg["review"].get("review_draft_prs", False):
                continue
            if is_bot_pr and not include_bots:
                skipped_historical_or_bot += 1
                continue
            if updated_after and updated_at and updated_at < updated_after:
                skipped_historical_or_bot += 1
                continue

            if last_sha != head_sha:
                pending.append(
                    {
                        "repo": repo,
                        "pr_number": pr_num,
                        "title": pr.get("title") or "",
                        "head_sha": head_sha,
                        "last_reviewed_sha": last_sha,
                        "mode": "incremental" if last_sha else "full",
                        "reason": "new_commits" if last_sha else "new_pr",
                        "trigger_comment_id": None,
                        "extra_focus": "",
                    }
                )

    print(
        json.dumps(
            {
                "watched_repos": repos,
                "pending_count": len(pending),
                "skipped_historical_or_bot": skipped_historical_or_bot,
                "pending": pending,
                "errors": errors,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _collect_review_context(
    gh: GHCLIClient,
    repo: str,
    pr_number: int,
    requested_mode: str,
) -> dict[str, Any]:
    pr = gh.get_pull_request(pr_number)
    head_obj = pr.get("head") or {}
    base_obj = pr.get("base") or {}
    head_sha = str(head_obj.get("sha") or "")
    base_sha = str(base_obj.get("sha") or "")
    base_ref = str(base_obj.get("ref") or "")
    head_repo_full = str((head_obj.get("repo") or {}).get("full_name") or repo)
    is_fork_pr = head_repo_full.lower() != repo.lower()

    config = _load_merged_repo_config(gh, base_ref, head_sha, is_fork_pr)
    comments = gh.list_issue_comments(pr_number)
    sticky_id, sticky_meta = find_existing_sticky_comment(comments)
    last_sha = str(sticky_meta.get("last_reviewed_sha") or "").strip()
    last_cid = int(sticky_meta.get("last_trigger_comment_id") or 0)

    pr_raw_files = gh.list_pull_request_files(pr_number)
    pr_diff_map: dict[str, ParsedFileDiff] = {}
    all_pr_parsed: list[ParsedFileDiff] = []
    for rf in pr_raw_files:
        fname = rf.get("filename") or ""
        if fname:
            pd = parse_patch(
                filename=fname,
                patch=rf.get("patch"),
                status=rf.get("status", "modified"),
                previous_filename=rf.get("previous_filename"),
                additions=int(rf.get("additions") or 0),
                deletions=int(rf.get("deletions") or 0),
            )
            pr_diff_map[fname] = pd
            all_pr_parsed.append(pd)

    target_raw_files = pr_raw_files
    scope_label = f"全量审查 (`{base_sha[:7]}` → `{head_sha[:7]}`)"

    if requested_mode in ("auto", "incremental") and last_sha and last_sha != head_sha:
        try:
            comp = gh.compare_commits(last_sha, head_sha)
            if comp.get("status") == "ahead" and comp.get("files"):
                target_raw_files = comp["files"]
                scope_label = f"增量审查 (`{last_sha[:7]}` → `{head_sha[:7]}`)"
            elif comp.get("status") != "identical":
                scope_label = f"全量审查（检测到 Rebase / Force Push，`{base_sha[:7]}` → `{head_sha[:7]}`）"
        except GitHubAPIError:
            scope_label = f"全量审查（历史提交已重写，`{base_sha[:7]}` → `{head_sha[:7]}`）"

    ignore_patterns = list(config["review"].get("ignore_patterns") or [])
    max_files = int(config["review"].get("max_files", 25))
    candidate_diffs: list[ParsedFileDiff] = []
    ignored_count = 0

    for rf in target_raw_files:
        fname = rf.get("filename") or ""
        status = rf.get("status", "modified")
        patch = rf.get("patch")
        if not fname or status == "removed" or not patch or should_ignore_file(fname, ignore_patterns):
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

    full_gr = run_deterministic_guardrails(all_pr_parsed, config.get("guardrails"))
    target_gr = run_deterministic_guardrails(candidate_diffs, config.get("guardrails"))
    guardrail_report = GuardrailReport(
        total_additions=full_gr.total_additions,
        total_deletions=full_gr.total_deletions,
        source_files_changed=full_gr.source_files_changed,
        test_files_changed=full_gr.test_files_changed,
        slice_grade=full_gr.slice_grade,
        slice_warning=full_gr.slice_warning,
        unrequested_markdown_files=full_gr.unrequested_markdown_files,
        deterministic_issues=target_gr.deterministic_issues,
    )

    if len(candidate_diffs) > max_files:
        ignored_count += len(candidate_diffs) - max_files
        candidate_diffs = candidate_diffs[:max_files]

    return {
        "pr": pr,
        "head_sha": head_sha,
        "base_sha": base_sha,
        "base_ref": base_ref,
        "config": config,
        "sticky_id": sticky_id,
        "last_trigger_comment_id": last_cid,
        "pr_diff_map": pr_diff_map,
        "candidate_diffs": candidate_diffs,
        "ignored_count": ignored_count,
        "scope_label": scope_label,
        "guardrail_report": guardrail_report,
    }


def cmd_prepare(
    repo: str,
    pr_number: int,
    mode: str,
    trigger_comment_id: int | None = None,
) -> int:
    """Prepare annotated `[L<num>]` diffs and deterministic guardrail hits for Antigravity to inspect."""
    gh = GHCLIClient(repo)
    if trigger_comment_id:
        gh.add_issue_comment_reaction(trigger_comment_id, "eyes")

    ctx = _collect_review_context(gh, repo, pr_number, mode)
    pr = ctx["pr"]
    cfg = ctx["config"]
    gr: GuardrailReport = ctx["guardrail_report"]
    max_chars = int(cfg["review"].get("max_patch_chars_per_file", 12000))

    out: list[str] = [
        f"# PR Review Packet: `{repo}` #{pr_number} — {pr.get('title')}",
        f"- **Head SHA**: `{ctx['head_sha']}` | **Base**: `{ctx['base_ref']}` (`{ctx['base_sha'][:7]}`)",
        f"- **Scope**: {ctx['scope_label']}",
        f"- **Slice Grade**: {gr.slice_grade} | **Tests Touched**: `{gr.test_files_changed}` | **Ignored Files**: `{ctx['ignored_count']}`",
        "",
        "## Repo-Specific Adversarial Red Lines (`custom_instructions`)",
        str(cfg["review"].get("custom_instructions") or "(default rules)").strip(),
        "",
    ]

    if gr.deterministic_issues:
        out.append("## Layer 1-2 Deterministic Guardrail Hits (Already Captured — Do Not Duplicate)")
        for hit in gr.deterministic_issues:
            out.append(f"- `{hit['path']}:L{hit['line']}` [{hit['severity']}]: {hit['title']} — {hit['phenomenon']}")
        out.append("")

    if gr.unrequested_markdown_files:
        out.append(f"## Unrequested Markdown Slop Detected: {gr.unrequested_markdown_files}")
        out.append("")

    out.append("## PR Author Description")
    out.append((pr.get("body") or "_（无描述）_")[:3000])
    out.append("")
    out.append("## Annotated File Diffs (`[L<num>]` = valid RIGHT-side GitHub line number)")

    for pf in ctx["candidate_diffs"]:
        out.append(f"### `{pf.filename}` ({pf.status}, +{pf.additions}/-{pf.deletions})")
        out.append("```diff")
        out.append(pf.render_annotated_patch(max_chars=max_chars))
        out.append("```")
        out.append("")

    print("\n".join(out))
    return 0


def cmd_publish(
    repo: str,
    pr_number: int,
    mode: str,
    input_json_path: Path,
    model_name: str,
    trigger_comment_id: int | None = None,
    dry_run: bool = False,
) -> int:
    """Validate Antigravity's JSON review findings and publish inline comments + sticky summary to GitHub."""
    gh = GHCLIClient(repo)
    ctx = _collect_review_context(gh, repo, pr_number, mode)
    review_data = json.loads(input_json_path.read_text(encoding="utf-8"))

    cfg = ctx["config"]
    review_cfg = cfg["review"]
    gr: GuardrailReport = ctx["guardrail_report"]
    head_sha = ctx["head_sha"]

    intent_text = str(review_data.get("intent_restatement") or review_data.get("walkthrough") or "").strip()
    file_summaries = [
        x for x in (review_data.get("file_summaries") or []) if isinstance(x, dict)
    ]
    unverified_gaps = [
        str(g) for g in (review_data.get("unverified_gaps") or []) if isinstance(g, str)
    ]
    agent_issues = [
        x for x in (review_data.get("issues") or []) if isinstance(x, dict)
    ]

    raw_issues = [*gr.deterministic_issues, *agent_issues]
    min_rank = SEVERITY_RANK.get(str(review_cfg.get("min_severity") or "suggestion").lower(), 2)
    require_evidence = bool(review_cfg.get("require_reproduction_evidence", True))
    existing_inline = collect_existing_inline_signatures(gh.list_review_comments(pr_number))

    filtered: list[dict[str, Any]] = []
    seen: set[tuple[str, int, str]] = set()
    is_manual = trigger_comment_id is not None

    for issue in raw_issues:
        sev = str(issue.get("severity") or "suggestion").lower()
        if SEVERITY_RANK.get(sev, 2) < min_rank:
            continue
        if not has_concrete_evidence(issue, require_evidence=require_evidence):
            print(f"[INFO] 实证门禁已剔除无实锤项: {issue.get('path')}:L{issue.get('line')} - {issue.get('title')}")
            continue
        path = str(issue.get("path") or "").strip()
        line = int(issue.get("line") or 0)
        title = str(issue.get("title") or "").strip()
        sig = (path, line, title.lower())
        if sig in seen:
            continue
        if (path, line) in existing_inline and not is_manual:
            continue
        seen.add(sig)
        filtered.append(issue)

    filtered.sort(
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

    for issue in filtered:
        path = str(issue.get("path") or "").strip()
        line = int(issue.get("line") or 0)
        raw_start = issue.get("start_line")
        start_line = int(raw_start) if (raw_start is not None and str(raw_start).strip().isdigit()) else None
        has_sugg = bool(isinstance(issue.get("suggestion"), str) and issue["suggestion"].strip())

        if len(inline_payloads) >= max_inline:
            fallback_issues.append((issue, f"超出单次行内评论上限 ({max_inline} 条)，已收拢至摘要"))
            continue

        ok, norm_start, norm_end, reason = validate_inline_comment_target(
            pr_file_diff=ctx["pr_diff_map"].get(path),
            line=line,
            start_line=start_line,
            has_suggestion=has_sugg,
        )
        if not ok:
            fallback_issues.append((issue, reason))
            continue

        body = INLINE_MARKER + "\n" + format_inline_comment_body(issue, include_suggestion=True)
        payload_item: dict[str, Any] = {
            "path": path,
            "line": norm_end,
            "side": "RIGHT",
            "body": body,
        }
        if norm_start is not None and norm_start < norm_end:
            payload_item["start_line"] = norm_start
            payload_item["start_side"] = "RIGHT"

        inline_payloads.append(payload_item)
        inline_issues.append(issue)

    if not dry_run and inline_payloads:
        rejected = submit_inline_reviews_resilient(
            gh=gh,  # type: ignore[arg-type]
            pr_number=pr_number,
            head_sha=head_sha,
            scope_label=ctx["scope_label"],
            review_comments_payload=inline_payloads,
            corresponding_issues=inline_issues,
        )
        if rejected:
            rej_ids = {id(r[0]) for r in rejected}
            inline_issues = [x for x in inline_issues if id(x) not in rej_ids]
            fallback_issues.extend(rejected)

    agent_llm_cfg = LLMConfig(
        provider="antigravity-cloud",
        api_key="native",
        model=model_name,
        base_url="cloud://antigravity",
    )
    summary_md = format_sticky_summary(
        head_sha=head_sha,
        llm_cfg=agent_llm_cfg,
        llm_executed=True,
        scope_label=ctx["scope_label"],
        reviewed_count=len(ctx["candidate_diffs"]),
        ignored_count=ctx["ignored_count"],
        guardrail_report=gr,
        verify_cmd_status=(None, ""),
        intent_restatements=[intent_text] if intent_text else [],
        file_summaries=file_summaries,
        unverified_gaps=unverified_gaps,
        inline_issues=inline_issues,
        fallback_issues=fallback_issues,
    )

    # Also persist `last_trigger_comment_id` in the hidden sticky metadata tag so `/review` isn't replayed!
    final_trig_id = trigger_comment_id or ctx["last_trigger_comment_id"]
    if final_trig_id:
        old_tag = f'<!-- ai-pr-reviewer-meta: {json.dumps({"last_reviewed_sha": head_sha}, ensure_ascii=False)} -->'
        new_tag = (
            "<!-- ai-pr-reviewer-meta: "
            + json.dumps(
                {"last_reviewed_sha": head_sha, "last_trigger_comment_id": final_trig_id},
                ensure_ascii=False,
            )
            + " -->"
        )
        summary_md = summary_md.replace(old_tag, new_tag, 1)

    if dry_run:
        print(summary_md)
    else:
        gh.upsert_issue_comment(pr_number, summary_md, ctx["sticky_id"])
        if trigger_comment_id:
            gh.add_issue_comment_reaction(trigger_comment_id, "rocket")

    print(
        f"[OK] Published review to {repo}#{pr_number} (inline={len(inline_issues)}, summary_fallback={len(fallback_issues)})"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Antigravity Cloud Native PR Reviewer CLI")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_scan = sub.add_parser("scan", help="Scan open PRs across watched repositories")
    p_scan.add_argument(
        "--repos",
        nargs="*",
        default=DEFAULT_WATCHED_REPOS,
        help="Repositories to scan (default: 5 core active repos)",
    )
    p_scan.add_argument(
        "--include-onboarding",
        action="store_true",
        help="Also include ci/poteto-ai-pr-review onboarding PRs in scan",
    )
    p_scan.add_argument(
        "--include-bots",
        action="store_true",
        help="Also include Dependabot / Renovate bot PRs",
    )
    p_scan.add_argument(
        "--updated-after",
        default="",
        help="ISO-8601 UTC timestamp watermark (skip untouched historical PRs older than this)",
    )

    p_prep = sub.add_parser("prepare", help="Prepare line-numbered diff & guardrails packet for a PR")
    p_prep.add_argument("--repo", required=True)
    p_prep.add_argument("--pr", type=int, required=True)
    p_prep.add_argument("--mode", choices=["auto", "full", "incremental"], default="auto")
    p_prep.add_argument("--trigger-comment-id", type=int, default=None)

    p_pub = sub.add_parser("publish", help="Validate and publish review JSON to GitHub PR")
    p_pub.add_argument("--repo", required=True)
    p_pub.add_argument("--pr", type=int, required=True)
    p_pub.add_argument("--mode", choices=["auto", "full", "incremental"], default="auto")
    p_pub.add_argument("--input", required=True, help="Path to structured review JSON file")
    p_pub.add_argument("--model", default="Gemini Carbon", help="Reviewer model display name")
    p_pub.add_argument("--trigger-comment-id", type=int, default=None)
    p_pub.add_argument("--dry-run", action="store_true")

    args = parser.parse_args(argv)
    if args.subcommand == "scan":
        return cmd_scan(
            args.repos,
            include_onboarding_branch=args.include_onboarding,
            include_bots=args.include_bots,
            updated_after=args.updated_after,
        )
    if args.subcommand == "prepare":
        return cmd_prepare(args.repo, args.pr, args.mode, args.trigger_comment_id)
    if args.subcommand == "publish":
        return cmd_publish(
            args.repo,
            args.pr,
            args.mode,
            Path(args.input),
            args.model,
            args.trigger_comment_id,
            args.dry_run,
        )
    return 1


if __name__ == "__main__":
    sys.exit(main())

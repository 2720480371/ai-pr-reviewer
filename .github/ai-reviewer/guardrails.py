"""Poteto Pyramid Layer 1-2: Zero-token deterministic guardrails & anti-slop scanner.

Inspired by Lauren Tan (@poteto)'s engineering principles:
1. Anything checkable deterministically belongs in code/CI checks, NOT prose prompts.
2. Excuse/band-aid comments and blind timers become "licenses" for future agents to copy anti-patterns.
3. Keep PRs narrow (vertical slices) and track whether tests co-change with production logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import fnmatch
import posixpath
import re
from typing import Any

from diff_parser import ParsedFileDiff

TEST_FILE_PATTERNS = (
    "*_test.go",
    "test_*.py",
    "*_test.py",
    "*.test.ts",
    "*.test.tsx",
    "*.spec.ts",
    "*.spec.tsx",
    "*.test.js",
    "*.spec.js",
    "tests/**",
    "__tests__/**",
)

SOURCE_EXTENSIONS = {
    ".go",
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".rs",
    ".java",
    ".kt",
    ".c",
    ".cc",
    ".cpp",
}

UNREQUESTED_MD_RE = re.compile(
    r"(?:^|/)(?:FIX|SUMMARY|NOTES|EXPLANATION|CHANGES|REPORT|ANALYSIS|DEBUG|TEMP|WALKTHROUGH)[-_A-Z0-9]*\.md$",
    re.IGNORECASE,
)

ALLOWED_MD_NAMES = {
    "readme.md",
    "changelog.md",
    "contributing.md",
    "license.md",
    "security.md",
    "agents.md",
    "claude.md",
    "gemini.md",
    "skill.md",
}

# Built-in deterministic anti-slop rules across Go / TypeScript / Python
DEFAULT_FORBIDDEN_PATTERNS: list[dict[str, Any]] = [
    {
        "id": "anti-slop-zero-timeout-hack",
        "glob": "*.{ts,tsx,js,jsx}",
        "pattern": r"\bsetTimeout\s*\([^,]+,\s*0\s*\)",
        "severity": "warning",
        "category": "bug",
        "title": "疑似 `setTimeout(..., 0)` 临时时序补丁",
        "message": (
            "裸 `setTimeout(..., 0)` 往往是用事件循环延迟掩盖状态竞态或生命周期缺陷（Cursor 183 定时器反模式）。"
            "请改为显式状态同步/事件回调，避免向代码库引入可被后续 Agent 模仿的脆弱时序补丁。"
        ),
    },
    {
        "id": "anti-slop-ts-ignore-naked",
        "glob": "*.{ts,tsx}",
        "pattern": r"@ts-ignore\b",
        "severity": "warning",
        "category": "maintainability",
        "title": "禁止裸 `@ts-ignore` 屏蔽类型系统护栏",
        "message": (
            "直接屏蔽编译器类型检查会破坏确定性防线。请修复底层类型签名；"
            "若确属第三方类型缺失，请改用带明确原因说明的 `@ts-expect-error`。"
        ),
    },
    {
        "id": "anti-slop-excuse-comment",
        "glob": "*",
        "pattern": r"(?://|#)\s*(?:HACK|WORKAROUND|TEMP(?:ORARY)?|先这样|临时绕过|临时方案|暂时这样|改动太大)\b",
        "severity": "suggestion",
        "category": "maintainability",
        "title": "检测到妥协/辩护型临时注释",
        "message": (
            "在 AI 协作代码库中，解释“为什么临时绕过”的注释会被后续 Agent 当作合法先例批量复制。"
            "建议直接修复根因，或将该约束转化为确定性测试/Issue 跟踪。"
        ),
    },
    {
        "id": "go-default-http-no-timeout",
        "glob": "*.go",
        "pattern": r"\bhttp\.(?:Get|Post|PostForm|Head)\s*\(",
        "severity": "warning",
        "category": "bug",
        "title": "禁止直接调用无超时的 `http.DefaultClient` 快捷方法",
        "message": (
            "Go 标准库 `http.Get/Post` 使用的 `http.DefaultClient` 默认没有任何超时限制，"
            "一旦下游服务挂起将导致 Goroutine 与连接永久泄漏。请使用配置了 `Timeout` 或绑定 `context.WithTimeout` 的 `*http.Client`。"
        ),
    },
    {
        "id": "python-requests-no-timeout",
        "glob": "*.py",
        "pattern": r"\brequests\.(?:get|post|put|delete|patch|head)\s*\([^)]*\)\s*$",
        "exclude_pattern": r"\btimeout\s*=",
        "severity": "warning",
        "category": "bug",
        "title": "`requests` 同步网络调用缺少 `timeout` 参数",
        "message": (
            "`requests` 默认永不超时，远端无响应时会永久阻塞当前工作线程/进程。"
            "请显式传入 `timeout=(connect_timeout, read_timeout)`。"
        ),
    },
    {
        "id": "python-bare-except-pass",
        "glob": "*.py",
        "pattern": r"^\s*except(?:\s+Exception|\s+BaseException)?\s*:\s*pass\s*$",
        "severity": "warning",
        "category": "bug",
        "title": "静默吞掉异常 (`except: pass`)",
        "message": "无条件吞掉异常会掩盖真实故障现场，建议捕获精确异常类型并记录上下文或显式向上抛出。",
    },
]


@dataclass
class GuardrailReport:
    """Summary of deterministic Layer 1-2 checks before LLM execution."""

    total_additions: int = 0
    total_deletions: int = 0
    source_files_changed: int = 0
    test_files_changed: int = 0
    slice_grade: str = "🟢 窄切片 (高信任)"
    slice_warning: str = ""
    unrequested_markdown_files: list[str] = field(default_factory=list)
    deterministic_issues: list[dict[str, Any]] = field(default_factory=list)

    @property
    def has_test_cochange(self) -> bool:
        return self.test_files_changed > 0


def _match_glob(filename: str, glob_expr: str) -> bool:
    norm = filename.lstrip("./")
    base = posixpath.basename(norm)
    # Expand simple brace globs like "*.{ts,tsx}"
    if "{" in glob_expr and "}" in glob_expr:
        prefix, rest = glob_expr.split("{", 1)
        inner, suffix = rest.split("}", 1)
        return any(
            _match_glob(norm, f"{prefix}{opt.strip()}{suffix}")
            for opt in inner.split(",")
        )
    if glob_expr.endswith("/**"):
        folder = glob_expr[:-3].rstrip("/")
        return norm == folder or norm.startswith(folder + "/")
    if "/" not in glob_expr:
        return fnmatch.fnmatchcase(base, glob_expr)
    return fnmatch.fnmatchcase(norm, glob_expr)


def is_test_file(filename: str) -> bool:
    return any(_match_glob(filename, pat) for pat in TEST_FILE_PATTERNS)


def is_source_file(filename: str) -> bool:
    if is_test_file(filename):
        return False
    _, ext = posixpath.splitext(filename.lower())
    return ext in SOURCE_EXTENSIONS


def run_deterministic_guardrails(
    parsed_files: list[ParsedFileDiff],
    guardrails_cfg: dict[str, Any] | None = None,
) -> GuardrailReport:
    """Execute zero-token static checks over the PR diff."""
    cfg = guardrails_cfg or {}
    report = GuardrailReport()

    max_recommended_lines = int(cfg.get("narrow_pr_max_lines", 400))
    max_recommended_files = int(cfg.get("narrow_pr_max_files", 10))
    enable_builtin = bool(cfg.get("enable_builtin_rules", True))
    check_unrequested_md = bool(cfg.get("flag_unrequested_markdown", True))

    rules: list[dict[str, Any]] = []
    if enable_builtin:
        rules.extend(DEFAULT_FORBIDDEN_PATTERNS)
    custom_rules = cfg.get("forbidden_patterns")
    if isinstance(custom_rules, list):
        rules.extend(r for r in custom_rules if isinstance(r, dict))

    disabled_ids = {str(x) for x in (cfg.get("disabled_rule_ids") or [])}
    compiled_rules: list[tuple[dict[str, Any], re.Pattern[str], re.Pattern[str] | None]] = []
    for rule in rules:
        rule_id = str(rule.get("id") or "")
        if rule_id and rule_id in disabled_ids:
            continue
        pat_str = str(rule.get("pattern") or "")
        if not pat_str:
            continue
        try:
            cre = re.compile(pat_str)
            excl_str = rule.get("exclude_pattern")
            excl_re = re.compile(str(excl_str)) if excl_str else None
            compiled_rules.append((rule, cre, excl_re))
        except re.error:
            continue

    for pf in parsed_files:
        report.total_additions += pf.additions
        report.total_deletions += pf.deletions

        if is_test_file(pf.filename):
            report.test_files_changed += 1
        elif is_source_file(pf.filename):
            report.source_files_changed += 1

        # Detect AI-generated recap/slop markdown files added to repo
        if check_unrequested_md and pf.status == "added" and pf.filename.lower().endswith(".md"):
            norm = pf.filename.lstrip("./")
            base_lower = posixpath.basename(norm).lower()
            if (
                base_lower not in ALLOWED_MD_NAMES
                and not norm.startswith(("docs/", ".github/", ".agents/"))
                and UNREQUESTED_MD_RE.search(norm)
            ):
                report.unrequested_markdown_files.append(pf.filename)

        # Do not scan reviewer guardrail config files against their own forbidden regex definitions
        norm_path = pf.filename.removeprefix("./").lstrip("/")
        if norm_path in (".github/ai-reviewer.toml", ".github/ai-reviewer/config.toml"):
            continue

        # Do not run anti-slop code patterns on test files unless rule explicitly targets tests
        in_test = is_test_file(pf.filename)

        for hunk in pf.hunks:
            for line_no in sorted(hunk.added_lines):
                code_line = hunk.right_lines.get(line_no, "")
                for rule, cre, excl_re in compiled_rules:
                    if in_test and not bool(rule.get("include_tests", False)):
                        continue
                    glob_expr = str(rule.get("glob") or "*")
                    if not _match_glob(pf.filename, glob_expr):
                        continue
                    if not cre.search(code_line):
                        continue
                    if excl_re and excl_re.search(code_line):
                        continue

                    rule_id = str(rule.get("id") or "custom-rule")
                    report.deterministic_issues.append(
                        {
                            "path": pf.filename,
                            "start_line": None,
                            "line": line_no,
                            "severity": str(rule.get("severity") or "warning").lower(),
                            "category": str(rule.get("category") or "maintainability").lower(),
                            "title": f"[确定性护栏 `{rule_id}`] {rule.get('title') or '违反仓库静态约束'}",
                            "phenomenon": str(rule.get("message") or ""),
                            "reproduction": f"新增代码行 `{pf.filename}:L{line_no}` 命中静态禁止模式 `{rule.get('pattern')}`",
                            "evidence": f"`{code_line.strip()[:160]}`",
                            "hardening": str(
                                rule.get("hardening")
                                or "该规则已固化于 `.github/ai-reviewer` 确定性护栏层（零 Token 自动拦截）。"
                            ),
                            "suggestion": rule.get("suggestion"),
                            "is_deterministic": True,
                        }
                    )

    total_churn = report.total_additions + report.total_deletions
    total_files = len(parsed_files)
    if total_churn <= max_recommended_lines and total_files <= max_recommended_files:
        report.slice_grade = f"🟢 窄切片 (`+{report.total_additions}/-{report.total_deletions}`, {total_files} 文件)"
    elif total_churn <= max_recommended_lines * 2 and total_files <= max_recommended_files * 2:
        report.slice_grade = f"🟡 中等切片 (`+{report.total_additions}/-{report.total_deletions}`, {total_files} 文件)"
    else:
        report.slice_grade = f"🟠 超宽 PR (`+{report.total_additions}/-{report.total_deletions}`, {total_files} 文件)"
        report.slice_warning = (
            f"当前 PR 变更达 `+{report.total_additions}/-{report.total_deletions}` 行（涉及 `{total_files}` 个文件），"
            "超出高信任窄切片阈值。宽 PR 会显著推高线上回滚率与审查盲区，后续建议按**垂直切片（Vertical Slices）**拆分为独立可验证的小 PR。"
        )

    return report

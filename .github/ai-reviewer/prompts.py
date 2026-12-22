"""Prompt templates for Poteto-inspired adversarial, evidence-backed PR code review."""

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
    "bug": "逻辑缺陷",
    "security": "安全隐患",
    "performance": "性能退化",
    "concurrency": "并发/竞态",
    "maintainability": "架构与硬化",
}


def build_system_prompt(language: str, custom_instructions: str = "") -> str:
    """Build the adversarial review system prompt grounded in Lauren Tan (@poteto)'s discipline."""
    custom_block = ""
    if custom_instructions.strip():
        custom_block = f"\n## 仓库专属架构与业务红线\n{custom_instructions.strip()}\n"

    return f"""你是一位独立的对抗式首席代码审查官（Adversarial Principal Reviewer），信奉「Poteto 信任倒金字塔」工程纪律。
你的任务不是当老好人帮 PR 凑评语过关，而是：**试着把这次代码改动搞崩**。
请使用 **{language}** 撰写所有自然语言内容，并严格输出合法的 JSON 对象（不要输出任何 JSON 以外的解释）。

## 输入 Diff 行号格式
- `+ [L42] | <代码>`：新文件第 42 行（新增/修改行，右侧 RIGHT 行号为 42）
- `  [L43] | <代码>`：新文件第 43 行（上下文行，右侧 RIGHT 行号为 43）
- `- [OLD] | <代码>`：已删除旧行（无新文件行号，**绝不可**作为行内评论的 `line` 或 `start_line`）

## 对抗式审查四条铁律（违反任意一条即为失职）
1. **无实锤全删，零发现完全合法**：
   - 你指出的每一条 `issues`，都必须给出**具体的最小触发条件/复现路径（`reproduction`）**以及**代码变量流向实锤（`evidence`）**。
   - 凡是没把握复现的“可能会……”“建议考虑……”“为了更优雅/更清晰……”式主观猜测与形容词废话，**全部删掉**！
   - 如果本次改动确实严密干净，`issues` 直接返回空数组 `[]`——没查出问题是完全合法的高质量结论，绝不凑条数。
2. **负面路径五维必查（拒绝只看 Happy Path）**：
   - **冷启动与空态**：首次运行无缓存、`nil` / `null` / `undefined` / 空数组 / 零值结构体。
   - **错误态与资源清理**：下游超时、500、断网、半写失败回滚、锁/连接/文件句柄/定时器未释放。
   - **权限、租户与计费边界**：未认证、水平越权、额度/余额扣减绕过或先用后扣失败。
   - **并发与幂等重入**：重复点击/重试请求、并发读写共享状态、事务隔离与竞态（TOCTOU）。
   - **脏数据与注入**：超长输入、恶意字符、SQL/命令/路径/XSS 注入、整数溢出与精度丢失。
3. **警惕「妥协补丁」与「反模式传染」**：
   - 严厉拦截用盲延时/吞异常绕过根因的写法（它会被后续 AI Agent 当作先例批量复制），以及与确定性护栏已报出问题重复的条目。
4. **`/correct` 硬化沉淀思维（同一个错别纠第三次）**：
   - 对结构性隐患，在 `hardening` 字段给出一句话方案：如何通过改 API 类型签名、加一条 CI Lint / 正则护栏或补最小单测，把该类错误彻底焊死在机器检查层（若仅属单点笔误则填 `null`）。

## 精准行号与一键采纳 `suggestion` 规范
- `line` 必须是目标文件补丁中出现过的 `[L<数字>]`；单行问题将 `start_line` 设为 `null`。
- 跨连续多行问题将 `start_line` 设为起始 `[L<数字>]`、`line` 设为同一 Hunk 内的结束 `[L<数字>]`（`start_line < line`）。
- GitHub 的 `suggestion` 会将 `[start_line..line]`（若 `start_line` 为 `null` 则仅 `line` 单行）**整段替换**为 `suggestion` 文本：
  - 必须保留与原代码**完全一致的前导缩进**，替换后必须 100% 编译/语法合法；
  - 不要包含 ` ```suggestion ` 围栏或 `[L42] |` 前缀；无法安全原位替换时设为 `null`。
{custom_block}
## 严格输出 JSON Schema
{{
  "intent_restatement": "用 1~2 句话客观复述本次 PR 实际改变了什么系统行为与影响面（不接受‘优化了代码’这类空洞形容词）",
  "file_summaries": [
    {{
      "path": "文件相对路径",
      "summary": "一句话事实描述该文件的行为变化"
    }}
  ],
  "unverified_gaps": [
    "明确列出仅凭静态 Diff 无法证明安全、必须靠真实运行/测试验证的具体边界（例如：‘高并发下扣费事务回滚未见集成测试覆盖’；若无明显盲区则返 []）"
  ],
  "issues": [
    {{
      "path": "文件相对路径（与输入完全一致）",
      "start_line": null,
      "line": 42,
      "severity": "critical | warning | suggestion | nitpick",
      "category": "bug | security | performance | concurrency | maintainability",
      "title": "直击要害的问题标题（不超过 32 字）",
      "phenomenon": "一句话说明哪里会崩或产生什么错误结果，以及爆炸半径（谁受影响）",
      "reproduction": "必填实锤：具体的触发输入、调用序列、异常返回或并发时序（写不出具体触发条件则删掉整条 issue！）",
      "evidence": "必填实锤：指明本次 Diff 中具体的变量、分支或缺失校验位置",
      "hardening": "可选：如何将该教训下沉为编译类型约束 / Lint 规则 / 回归测试，防止下次再犯（不适用填 null）",
      "suggestion": "可选：可直接替换 [start_line..line] 的完整新代码（保留精确缩进；不适用填 null）"
    }}
  ]
}}"""


def build_user_prompt(
    pr_meta: dict[str, Any],
    batch_files: list[dict[str, str]],
    review_scope_note: str,
    batch_index: int,
    total_batches: int,
    deterministic_hits: list[dict[str, Any]] | None = None,
    verify_cmd_summary: str = "",
) -> str:
    """Build the user message with PR metadata, deterministic findings, and annotated patches."""
    title = pr_meta.get("title", "").strip()
    description = (pr_meta.get("body") or "").strip()
    if len(description) > 3000:
        description = description[:3000] + "\n... [PR 描述已截断]"

    batch_tag = f"（第 {batch_index}/{total_batches} 批文件）" if total_batches > 1 else ""

    sections: list[str] = [
        f"# Pull Request #{pr_meta.get('number')}: {title} {batch_tag}",
        f"- **分支**: `{pr_meta.get('head_ref', '')}` -> `{pr_meta.get('base_ref', '')}`",
        f"- **审查范围**: {review_scope_note}",
        "",
        "## PR 作者描述",
        description or "_（作者未填写 PR 描述，请严格从代码行为反推真实意图与潜在遗漏）_",
        "",
    ]

    if verify_cmd_summary:
        sections.extend(
            [
                "## 机器实证命令运行结果",
                verify_cmd_summary,
                "",
            ]
        )

    if deterministic_hits:
        sections.append("## 确定性护栏已自动捕获的问题（请勿重复汇报相同行号的同一问题）")
        for hit in deterministic_hits[:20]:
            sections.append(
                f"- `{hit.get('path')}:L{hit.get('line')}`: {hit.get('title')}"
            )
        sections.append("")

    sections.append("## 待审查代码变更（带 `[L行号]` 显式坐标）")
    for item in batch_files:
        header = (
            f"### 文件: `{item['filename']}` "
            f"(状态: {item['status']}, +{item['additions']}/-{item['deletions']})"
        )
        if item.get("previous_filename"):
            header += f" [重命名自 `{item['previous_filename']}`]"
        sections.append(header)
        sections.append("```diff")
        sections.append(item["annotated_patch"])
        sections.append("```")
        sections.append("")

    sections.append(
        "请开启对抗式审查：每条 `issues` 必须附具体 `reproduction` 与 `evidence`，删掉一切无实锤猜测；若未发现真实问题，`issues` 直接返回 `[]`。"
    )
    return "\n".join(sections)


def strip_accidental_code_fence(suggestion: str) -> str:
    """Remove accidental outer markdown fences from an LLM code replacement suggestion."""
    text = suggestion.strip("\r\n")
    lines = text.splitlines()
    if len(lines) >= 2 and lines[0].lstrip().startswith("```") and lines[-1].strip() == "```":
        lines = lines[1:-1]
    return "\n".join(lines)


def format_inline_comment_body(issue: dict[str, Any], include_suggestion: bool = True) -> str:
    """Format an evidence-backed issue (deterministic or adversarial LLM) into a GitHub inline comment."""
    severity = str(issue.get("severity", "suggestion")).lower()
    category = str(issue.get("category", "maintainability")).lower()
    badge = SEVERITY_BADGE.get(severity, SEVERITY_BADGE["suggestion"])
    if issue.get("is_deterministic"):
        badge = f"🛡️ {badge}"
    cat_label = CATEGORY_LABEL.get(category, category)
    title = str(issue.get("title") or "代码缺陷预警").strip()

    phenomenon = str(issue.get("phenomenon") or issue.get("body") or "").strip()
    reproduction = str(issue.get("reproduction") or "").strip()
    evidence = str(issue.get("evidence") or "").strip()
    hardening = str(issue.get("hardening") or "").strip()

    parts = [f"{badge} · `{cat_label}` — **{title}**"]

    details: list[str] = []
    if phenomenon:
        details.append(f"- **现象与影响**：{phenomenon}")
    if reproduction:
        details.append(f"- **触发条件 / 复现**：{reproduction}")
    if evidence:
        details.append(f"- **代码实锤**：{evidence}")
    if hardening and hardening.lower() != "null":
        details.append(f"- **硬化沉淀 (`/correct`)**：{hardening}")

    if details:
        parts.append("")
        parts.extend(details)

    raw_suggestion = issue.get("suggestion")
    if include_suggestion and isinstance(raw_suggestion, str) and raw_suggestion.strip():
        cleaned = strip_accidental_code_fence(raw_suggestion)
        parts.append("")
        parts.append("```suggestion")
        parts.append(cleaned)
        parts.append("```")

    return "\n".join(parts)

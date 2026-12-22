# 🤖 AI PR Reviewer — GitHub Actions 自动代码审查工作流

一套**零第三方 Python 依赖**（纯 Python 3.12 标准库，无需 `pip install`，秒级启动且无供应链投毒风险）的 GitHub Pull Request AI 自动审查方案。

## ✨ 核心特性

- **双引擎多模型兼容**：开箱支持 **Google Gemini** 与所有 **OpenAI 兼容接口**（OpenAI、DeepSeek、OpenRouter、硅基流动、通义千问 DashScope、OneAPI 等），甚至自动兼容带 `<think>` 标签的推理模型（如 DeepSeek-R1）。
- **总体摘要 + 逐行 `suggestion` 一键修改**：
  - 自动维护并原地更新**单条置顶 PR 审查报告**（含变更摘要、文件改动折叠表、严重度统计），不刷屏 PR 时间线。
  - 精准给 Diff 代码行添加 `[L行号]` 显式坐标，发表 GitHub **行内评论（Inline Review Comments）** 并附带 ```` ```suggestion ```` 代码块，开发者可在网页上点击 **Commit suggestion** 一键采纳修复。
- **真正的增量审查（Incremental Review）**：
  - 首次打开 PR 时执行全量审查，并在摘要评论中记录隐藏的 `last_reviewed_sha` 状态。
  - 后续每次 `git push` 仅对比上次已审提交到最新提交之间的**增量变更**，大幅节省 Token 并避免重复评论；若检测到 `git rebase` / `force push`，自动平滑回退为全量审查。
- **`/review` 评论指令与定向审查**：
  - `/review` 或 `/review full`：手动触发整个 PR 的全量重审
  - `/review inc`：手动触发增量审查
  - `/review 重点检查并发锁与 SQL 注入风险`：携带自定义关注点触发定向审查
  - 内置触发者身份鉴权（默认仅允许仓库 `OWNER` / `MEMBER` / `COLLABORATOR` 触发），防止公开仓库被路人恶意刷评论消耗额度；触发后自动在评论上添加 👀 与 🚀 状态反馈。
- **安全隔离（防 Fork PR 窃取密钥）**：通过 GitHub REST API 拉取补丁，配合 `sparse-checkout` 仅检出默认分支 `.github` 脚本，绝不在持有 API Key 的 Runner 上执行不可信外部代码。

---

## 📁 目录结构

```text
ai-pr-reviewer/
├── .github/
│   ├── workflows/
│   │   └── ai-pr-review.yml        # GitHub Actions 工作流文件
│   └── ai-reviewer/
│       ├── config.toml             # 审查规则、忽略文件列表、提示词自定义配置
│       ├── reviewer.py             # 主调度引擎（事件解析、增量对比、分批与容错）
│       ├── diff_parser.py          # Unified Diff 行号标注器与 GitHub Hunk 区间校验器
│       ├── llm_client.py           # OpenAI 兼容接口 & Gemini REST 客户端（含重试与 JSON 提取）
│       ├── github_client.py        # GitHub REST API v3 客户端
│       └── prompts.py              # 高信噪比系统提示词与行内 suggestion 渲染模板
├── action.yml                      # 可选：作为独立 Reusable Action 供多仓库统一引用
└── tests/                          # 完整单元测试与端到端模拟测试套件
```

---

## 🚀 快速接入指南

你可以任选**单仓库直接复制**或**多仓库共享 Action**两种接入方式：

### 方式一：复制到现有仓库（最简单，推荐单项目使用）

1. 将本项目的 `.github/workflows/ai-pr-review.yml` 和 `.github/ai-reviewer/` 目录复制到你目标仓库的 `.github/` 下。
2. 打开目标 GitHub 仓库页面，进入 **Settings** → **Secrets and variables** → **Actions**：
   - 在 **Secrets** 标签页新增以下密钥之一（`GITHUB_TOKEN` 由 GitHub 自动提供，无需手动创建）：
     - 使用 Gemini：添加 `GEMINI_API_KEY`
     - 使用 OpenAI / DeepSeek / OpenRouter 等：添加 `OPENAI_API_KEY`
   - *（可选）* 在 **Variables** 标签页配置模型与接口地址（详见下方配置表）。
3. 确保仓库 **Settings** → **Actions** → **General** → **Workflow permissions** 已勾选 **Read and write permissions**（或保持默认，工作流中已声明 `pull-requests: write` 与 `issues: write`）。
4. 提交并创建任意 Pull Request，AI 审查即会自动运行！

### 方式二：作为独立共享 Action 供多个仓库复用

如果你维护多个仓库，可以将本仓库推送到例如 `your-name/ai-pr-reviewer`，然后在其他业务仓库只需新建 `.github/workflows/ai-pr-review.yml`：

```yaml
name: AI PR Code Review
on:
  pull_request:
    types: [opened, synchronize, reopened, ready_for_review]
  issue_comment:
    types: [created]

concurrency:
  group: ai-pr-review-${{ github.repository }}-${{ github.event.pull_request.number || github.event.issue.number }}
  cancel-in-progress: true

permissions:
  contents: read
  pull-requests: write
  issues: write

jobs:
  review:
    runs-on: ubuntu-latest
    if: >-
      github.event_name == 'pull_request' ||
      (github.event_name == 'issue_comment' && github.event.issue.pull_request != null && startsWith(github.event.comment.body, '/review'))
    steps:
      - uses: your-name/ai-pr-reviewer@main
        with:
          gemini_api_key: ${{ secrets.GEMINI_API_KEY }}
          openai_api_key: ${{ secrets.OPENAI_API_KEY }}
          openai_base_url: ${{ vars.OPENAI_BASE_URL }}
          openai_model: ${{ vars.OPENAI_MODEL }}
```

---

## ⚙️ 模型配置示例（Secrets & Variables）

| 接入平台 | Repository Secrets（机密） | Repository Variables（普通变量，可选） |
| :--- | :--- | :--- |
| **Google Gemini** | `GEMINI_API_KEY` = `AIza...` | `GEMINI_MODEL` = `gemini-2.5-pro`（或 `gemini-2.5-flash`） |
| **OpenAI 官方** | `OPENAI_API_KEY` = `sk-...` | `OPENAI_MODEL` = `gpt-4.1` |
| **DeepSeek** | `OPENAI_API_KEY` = `sk-...` | `OPENAI_BASE_URL` = `https://api.deepseek.com/v1`<br>`OPENAI_MODEL` = `deepseek-chat`（或 `deepseek-reasoner`） |
| **OpenRouter** | `OPENAI_API_KEY` = `sk-or-...` | `OPENAI_BASE_URL` = `https://openrouter.ai/api/v1`<br>`OPENAI_MODEL` = `anthropic/claude-sonnet-4` |
| **硅基流动 SiliconFlow** | `OPENAI_API_KEY` = `sk-...` | `OPENAI_BASE_URL` = `https://api.siliconflow.cn/v1`<br>`OPENAI_MODEL` = `deepseek-ai/DeepSeek-V3` |

> 若同时配置了 `GEMINI_API_KEY` 和 `OPENAI_API_KEY`，可通过设置变量 `AI_PROVIDER` 为 `gemini` 或 `openai` 来指定使用哪一个。

---

## 🛠️ 自定义团队审查规则（`config.toml`）

编辑 `.github/ai-reviewer/config.toml` 即可按项目定制：

- `language`：审查输出语言（默认 `"简体中文"`，可改为 `"English"` 等）
- `min_severity`：最低输出级别（`"critical"` | `"warning"` | `"suggestion"` | `"nitpick"`，默认过滤过于琐碎的 `nitpick`）
- `max_files` / `max_inline_comments`：单次审查的最大文件数与最大行内评论条数
- `review_draft_prs`：是否自动审查草稿 PR（默认 `false`，转为正式 PR 时自动触发）
- `ignore_patterns`：忽略锁文件、构建产物、代码生成文件的 Glob 列表
- `custom_instructions`：写入团队特有的技术栈规范（例如微服务鉴权规范、ORM 性能禁忌、错误处理约定等）

---

## 🧪 本地命令行调试与单元测试

运行完整单元测试套件：

```bash
python3 -m unittest discover -s tests -v
```

在本地针对真实 GitHub PR 执行 `--dry-run` 预览（只打印审查结果，不向 GitHub 发送评论）：

```bash
export GITHUB_TOKEN="ghp_xxx"
export GEMINI_API_KEY="AIza_xxx"   # 或 OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL
python3 .github/ai-reviewer/reviewer.py --repo owner/repo --pr 12 --mode full --dry-run
```

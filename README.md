# 🛡️ AI PR Reviewer — 融合「土豆姐 (Lauren Tan / `@poteto`)」工程思想的对抗式代码审查引擎

一套**零第三方 Python 依赖**（纯 Python 3.12 标准库，无需 `pip install`，秒级启动且零供应链投毒风险）的跨仓库可复用 GitHub Pull Request 审查 Action。

---

## 🧠 核心工程思想（The Poteto Pyramid 落地机制）

参考 Lauren Tan（`@poteto`，《All Code Is Slop (Except Mine)》与 `pstack` 方法论）的五层信任倒金字塔，本审查引擎彻底摒弃传统 AI 审代码“凑条数、说好话、堆废话建议”的低信任循环：

1. **L1–L2 确定性护栏先行（零 Token 秒级拦截，`guardrails.py`）**
   - *“凡是能写进代码与自动检查里的规则，统统从提示词里踢出去。”*
   - **窄 PR / 垂直切片（Vertical Slices）度量**：自动评估 PR 变更规模，对横跨过多文件或行数的宽 PR 发出拆分预警，降低合并回滚率。
   - **反「妥协补丁与辩护型注释」扫描**：自动拦截裸 `setTimeout(..., 0)` 时序补丁（Cursor 183 定时器教训）、裸 `http.Get/Post`（Go `DefaultClient` 无超时泄漏）、`requests.get` 缺 `timeout`、`@ts-ignore` 屏蔽类型系统、`except: pass` 吞异常及 `HACK/临时绕过` 辩护注释，防止坏代码成为后续 Agent 模仿的“合法许可证”。
   - **反垃圾总结 Markdown 污染**：拦截未经请求合入主干的 `FIX_SUMMARY.md`、`NOTES.md` 等 AI 过程小作文。
   - **测试协同监控**：自动核查业务源码变更是否伴随自动化测试更新，未覆盖时显式标记**未验证**。
2. **L3–L4 对抗式破绽推演 & 实证门禁（“试着把这次改动搞崩”）**
   - **审干分离**：在独立洁净的 GitHub Actions 上下文中只依据 Diff、行为契约与静态护栏结论进行对抗推演，支持接入与日常写代码不同的模型交叉审查。
   - **无实锤全删（Evidence Gate）**：每条问题必须同时给出**现象与爆炸半径**、**最小触发条件/复现路径（`reproduction`）**与**代码变量实锤（`evidence`）**。代码层门禁自动剔除“建议考虑……”“可能会更优雅……”等无触发路径的主观臆测；**零发现（0 Issues）是完全合法的高信任结论**。
   - **负面路径五维必查**：强制沿 **冷启动/空态 → 错误态/资源释放 → 权限与计费配额边界 → 并发/幂等重入 → 脏数据/注入** 寻找破绽。
   - **诚实暴露未验证盲区（Unverified Gaps）**：*“写明‘未验证’，比编一个‘已通过’强一百倍”*——把仅凭 Diff 无法证明安全的运行时边界单独列出，将人工 Review 压缩为“只看实证面板与未验证盲区”。
3. **`/correct` 硬化沉淀闭环（同一个错别纠第三次）**
   - 每条结构性隐患附带 `/correct` 硬化建议；业务仓库只需将踩过的坑写进自身 `.github/ai-reviewer.toml` 的 `[[guardrails.forbidden_patterns]]`，即可焊死为零 Token 机器检查。

---

## 🚀 多仓库复用接入方式

在任意业务仓库中创建以下两个轻量文件（**甚至无需在业务工作流中执行 `actions/checkout`**，引擎会自动通过 GitHub API 读取业务仓库的 `.github/ai-reviewer.toml`）：

### 1. `.github/workflows/ai-pr-review.yml`

```yaml
name: AI PR Code Review

on:
  pull_request:
    types: [opened, synchronize, reopened, ready_for_review]
  issue_comment:
    types: [created]
  workflow_dispatch:
    inputs:
      pr_number:
        description: "目标 Pull Request 编号"
        required: true
        type: string
      mode:
        description: "审查模式 (full | incremental | auto)"
        required: false
        default: "full"
        type: choice
        options: [full, incremental, auto]
      focus:
        description: "（可选）指定怀疑点或审查重心"
        required: false
        type: string

concurrency:
  group: ai-pr-review-${{ github.repository }}-${{ github.event.pull_request.number || github.event.issue.number || github.event.inputs.pr_number }}
  cancel-in-progress: true

permissions:
  contents: read
  pull-requests: write
  issues: write

jobs:
  ai-review:
    name: Poteto Adversarial PR Review
    runs-on: ubuntu-latest
    if: >-
      github.event_name == 'pull_request' ||
      github.event_name == 'workflow_dispatch' ||
      (
        github.event_name == 'issue_comment' &&
        github.event.issue.pull_request != null &&
        (
          startsWith(github.event.comment.body, '/review') ||
          startsWith(github.event.comment.body, ' /review')
        )
      )
    steps:
      - name: Run AI PR Reviewer
        uses: 2720480371/ai-pr-reviewer@main
        with:
          github_token: ${{ secrets.GITHUB_TOKEN }}
          gemini_api_key: ${{ secrets.GEMINI_API_KEY }}
          gemini_model: ${{ vars.GEMINI_MODEL }}
          gemini_base_url: ${{ vars.GEMINI_BASE_URL }}
          openai_api_key: ${{ secrets.OPENAI_API_KEY }}
          openai_base_url: ${{ vars.OPENAI_BASE_URL }}
          openai_model: ${{ vars.OPENAI_MODEL }}
          ai_provider: ${{ vars.AI_PROVIDER }}
```

### 2. `.github/ai-reviewer.toml`（可选，按业务仓库技术栈定制护栏）

```toml
[review]
custom_instructions = """
1. 重点核查计费扣减原子性、并发锁与上游代理超时释放。
"""

# /correct 沉淀：把团队踩过的坑焊成零 Token 静态护栏
[[guardrails.forbidden_patterns]]
id = "go-ignored-tx-rollback"
glob = "*.go"
pattern = '_\s*=\s*tx\.Commit\('
severity = "critical"
category = "bug"
title = "禁止忽略数据库事务 Commit 返回的 error"
message = "忽略 tx.Commit() 错误会导致写入静默丢失且向客户端返回假成功。"
```

---

## ⚙️ Secrets & Variables 配置（完美兼容自建 NewAPI / Sub2API / Gemini / DeepSeek）

在业务仓库的 **Settings → Secrets and variables → Actions** 中配置（即便暂未配置 API Key，**L1–L2 确定性静态护栏也会在每次 PR 时免费自动运行**）：

| 接入渠道 | Secrets（机密） | Variables（普通变量，可选） |
| :--- | :--- | :--- |
| **自建 NewAPI / Sub2API 聚合站** | `OPENAI_API_KEY` = `sk-...` | `OPENAI_BASE_URL` = `https://你的聚合站域名/v1`<br>`OPENAI_MODEL` = `claude-sonnet-4-5` 或 `gemini-2.5-pro` 等 |
| **Google Gemini 官方** | `GEMINI_API_KEY` = `AIza...` | `GEMINI_MODEL` = `gemini-2.5-pro` |
| **DeepSeek 官方** | `OPENAI_API_KEY` = `sk-...` | `OPENAI_BASE_URL` = `https://api.deepseek.com/v1`<br>`OPENAI_MODEL` = `deepseek-chat`（或 `deepseek-reasoner`） |

---

## 💬 PR 评论区交互指令

- `/review` 或 `/review full`：执行全量对抗式重审
- `/review inc`：仅针对上次已审 Commit 之后的新增改动执行增量审查
- `/review 重点检查高并发下余额扣减会不会双花`：带着明确怀疑点发起定向爆破审查

---

## ☁️ Antigravity 云端直审模式（零服务器、零 API Key、零 Actions 分钟数消耗）

当私有仓库不想消耗 GitHub Actions 托管分钟数时，可直接在各业务仓库仅保留 `.github/ai-reviewer.toml` 护栏配置文件，由 **Antigravity Cloud Agent** 定时或按需通过内置 `agent_cli.py` 直接完成跨文件对抗式审查并回写 GitHub PR 评论：

```bash
# 1. 毫秒级扫描全部受监控仓库中待审/有增量推送/有 /review 指令的打开 PR
python3 .github/ai-reviewer/agent_cli.py scan

# 2. 为目标 PR 组装带 [L行号] 坐标的增量补丁与零成本 L1-L2 确定性护栏结果
python3 .github/ai-reviewer/agent_cli.py prepare --repo 2720480371/Newapi --pr 147 --mode auto

# 3. 经实锤门禁 + Diff Hunk 行区间校验后，将行内 suggestion 与置顶 Poteto 实证面板回写至 PR
python3 .github/ai-reviewer/agent_cli.py publish --repo 2720480371/Newapi --pr 147 --input /tmp/review.json
```

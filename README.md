# MLangChain v3.1 — Lean DeepSeek-Native SFT & DPO Data Engine

一个精简、严谨、原生面向 **DeepSeek** 的多智能体大模型后训练数据合成引擎（核心代码约 3,000 行、13 个高内聚模块）。单条 4 节点闭环流水线即可同步产出经过校验的 **SFT 指令数据**（OpenAI `messages` / ShareGPT / Alpaca，以及 `deepseek-reasoner` 的纯净 `<think>` 推理蒸馏格式）与 **DPO / ORPO 偏好对**（`chosen` / `rejected`）。

> 无需昂贵的第三方搜索 API（无 Tavily 依赖），也不堆砌冗余外围模块，把全部复杂度收敛在四个经消融验证的核心机制上：**黑盒执行驱动代码校验、正反序位置偏置过滤、首轮冻结 Checklist 确定性计分、以及同步回滚的异步批处理底座**。

---

## 系统架构

![MLangChain v3.1 精简 4 节点闭环架构](docs/assets/architecture_pipeline.png)

> 整体数据流：零 LLM 成本的规则路由 `classify_task()` → `GeneratorAgent`（正交策略 Best-of-N / `reasoner` 纯净 `<think>`）→ 按任务分流（`CODE` 先走黑盒沙箱客观决胜，非 `CODE` 走正反序 `PairwiseJudge`）→ `CriticAgent`（首轮冻结 5 项原子 Checklist 确定性算分）⇄ `TrackProgress`（`best_draft` 与 `best_critique` 同步回滚 + 早停）⇄ `RefinerAgent` → `Finalize` 同步导出 **SFT** 与 **DPO**。

---

## 核心机制

1. **四层代码可验证防线与零噪声 DPO 门禁（RLVR 思路）**
   - **严格黑盒接口存根**（[code_sandbox.py](src/core/code_sandbox.py) + [test_generator.py](src/core/test_generator.py)）：AST 仅提取公开函数/类签名，剥离实现体、私有属性及未要求的 `__len__` 等 dunder，杜绝测试用例过拟合某个候选的内部实现。
   - **三层隔离沙箱测试**：单进程分用例运行 `functional`（核心功能）+ `edge`（边界/防原地篡改）+ `oracle`（固定随机种子暴力对拍），施加 AST 安全拦截、清除宿主机环境变量及 POSIX `RLIMIT`（CPU / 内存 / 禁止写文件）。
   - **失败归因与按需 `0/K` `TestAuditor`**：区分真实逻辑失败（`logic_fail`）与接口不匹配（`interface_mismatch`）；仅在同签名多候选 `0/K` 全败时触发一次轻量 `TestAuditor`——判定为测试写错（`test_bug`）则隔离防误杀，判定为共同盲区（`common_bug`）则保留并交由 `Refiner` 修复。
   - **先执行、再判胜负**：`CODE` 任务 `Best-of-N >= 2` 先跑完同套黑盒测试；仅当胜者逻辑全过且败者存在真实 `logic_fail`（或执行崩溃）时才产出客观的 `execution_verified` DPO 偏好对，平局则诚实回落给 `PairwiseJudge`。

![四层代码可验证防线与零噪声 DPO 门禁](docs/assets/code_verification_shield.png)

2. **首轮冻结 Checklist 确定性计分 & 正反序成对裁判**
   - `CriticAgent` 首轮针对本题拟定 5 条原子检查项（2 核心 + 3 标准，仅判 `pass / partial / fail`），由 Python 按权重确定性算分（核心项失败硬压分 ≤7.2）；第 2 轮起**严格冻结沿用首轮同一套检查项**，杜绝多轮复评临时换尺子（Moving Goalpost）。
   - `PairwiseJudge` 执行 **A/B 与 B/A 正反序交换检验**，自动过滤 LLM 裁判常见的位置偏置噪声，仅正反序一致且分差达标时才写入 `dpo_pairs.jsonl`。
   - 原生支持**异构模型交叉评审**（如 `--model deepseek-chat --critic-model deepseek-reasoner`），缓解同模型自评偏置（Self-Preference）。

3. **异步批处理、断点续传与 MinHash-LSH 去重**
   - `asyncio.Semaphore` 限流并发 + `_ScopedLLMProxy` 精确统计每条任务的 Token、DeepSeek KV 前缀缓存命中率与预估费用（CNY）。
   - `checkpoint.jsonl` 逐条落盘：中断重跑自动跳过已成功任务、**自动重试此前失败的任务**。
   - 纯 Python **MinHash + LSH** 近似去重（3-gram Shingling，`num_perm=64, bands=16, rows=4`，在阈值 $s=0.80$ 下理论碰撞召回率 $99.98\%$，碰撞后再做精确 Jaccard 二次校验保证零误杀）。

![MinHash-LSH 理论召回曲线与异步断点续传流水线](docs/assets/lsh_and_batch_engine.png)

---

## 实证消融实验（可复现）

使用 [scripts/run_ablation.py](scripts/run_ablation.py) 在 6 道高区分度题目（4 道易踩边界坑算法题：`LFUCache`、含一元负号与向零截断除法的表达式求值、防原地篡改区间插入合并、最小覆盖子串 + 2 道深度推理题：`RoPE vs ALiBi`、`DPO 推导`）上实测三组配置，4 道代码题全部使用**独立手写、流水线完全不可见的 Ground-Truth 暴力对拍测试**验真（模型均为 `deepseek-chat`，`max_iterations=2`，`threshold=8.5`）：

![三组 DeepSeek 实证消融结果对比](docs/assets/ablation_results.png)

| 配置 | 独立 CODE GT 通过率 | 首轮均分 (±σ) | 终轮均分 | Refiner 触发 | 采集 DPO 对（客观执行验证） | 6 题总成本 (CNY) | 前缀缓存命中率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A0: Baseline** (`N=1`, 整体打分, 无沙箱) | 4 / 4 (100%) | 8.33 (±0.47) | 8.50 | 4 / 6 | 1 (0 exec) | ¥0.1381 | 13.9% |
| **A1: +Frozen Checklist** (`N=1`, 无沙箱) | **3 / 4 (75%)** | 8.93 (±0.36) | 8.93 | 0 / 6 | 0 (0 exec) | ¥0.0718 | 40.1% |
| **A2: Full v3.1** (`N=3`, 执行驱动 + Checklist) | **4 / 4 (100%)** | 9.06 (±0.35) | 9.06 | 0 / 6 | **6 (1 exec, 100% GT valid)** | ¥0.2835 | 17.3% |

### 诚实的实验观察（复现即可验证）
1. **无沙箱时，纯 LLM 评审对真实代码 Bug 存在盲区**：在 `A1` 中，`deepseek-chat` 即使套用了 5 项 Checklist，仍给一条**有真实逻辑 Bug 的 `LFUCache`（连自测 `assert cache.get(1) == 1` 都失败）打出了 `9.29 / 10`** 并直接放行；只有接入黑盒执行沙箱才能提供客观真值信号。
2. **执行驱动 Best-of-N 能以低成本同步稳定产出高质量 DPO**：`A2` 在 6 题上同步产出 **6 条 DPO 偏好对**（其中 `eval_expr` 的 `execution_verified` 偏好对经独立 Ground-Truth 验证 `chosen=PASS / rejected=FAIL`，100% 有效），单题平均成本约 ¥0.047。
3. **权重阈值耦合现象**：在 `2 critical (w=2) + 3 standard (w=1)`（总权 7）的设定下，1 项核心 `partial` 得分为 `6/7 × 10 = 8.57`，恰好略高于默认早停阈值 `8.50`，导致同模型 `deepseek-chat` 评审时 `A1/A2` 均在首轮早停；若希望任何核心项 `partial` 都触发 `Refiner`，可将 `--threshold` 调至 `9.0` 或开启异构 `--critic-model deepseek-reasoner`。

---

## 快速开始

### 1. 安装（推荐 `uv`）

```bash
uv venv .venv --python 3.10
source .venv/bin/activate
uv pip install -e ".[dev]"
```

### 2. 配置 DeepSeek API Key

```bash
cp .env.example .env
# 在 .env 中填入 DEEPSEEK_API_KEY
```

### 3. 运行示例

```bash
# 单条合成并导出 SFT + DPO
python main.py -t "用 Python 实现支持 O(1) get/put 的 LRU 缓存，不依赖 OrderedDict" -o data/output/demo

# 使用 deepseek-reasoner 生成纯净 <think> 推理链蒸馏样本
python main.py -t "证明多头注意力中点积除以 sqrt(d_k) 的方差稳定性" --model deepseek-reasoner

# 异构交叉评审（deepseek-chat 生成 + deepseek-reasoner 严格 Checklist 审查）
python main.py -t "对比 RoPE 与 ALiBi 的长上下文外推权衡" --model deepseek-chat --critic-model deepseek-reasoner

# 批量异步合成（断点续传 + MinHash 去重 + SFT/DPO 同步导出）
python main.py -i data/input/sample_tasks.txt -o data/output/batch_v1 \
  --formats messages,sharegpt,alpaca --concurrency 4 --best-of-n 2

# 复现 3 组消融实验
PYTHONPATH=. python scripts/run_ablation.py
```

---

## 离线单元测试（零 API 消耗）

```bash
pytest -v
```

21 项基于 `FakeDeepSeekClient` 的确定性离线回归测试覆盖：防 `Refiner` 覆盖、冻结 Checklist 与同步回滚、正反序位置偏置过滤、AST 沙箱安全与内存/超时限制、黑盒存根防泄漏、`0/K` `TestAuditor` 区分 `test_bug`/`common_bug`、MinHash-LSH 去重及断点续传。

---

## 安全边界与设计假设

- **沙箱边界**：`CodeSandbox` 采用 AST 静态策略拦截 + 独立临时目录 + 清除宿主机环境变量 + POSIX `RLIMIT`（CPU / 内存 / 禁止写文件 / 句柄上限），适用于单机验证受控 LLM 生成的算法代码；若部署至多租户不可信代码生产环境，建议外层叠加 Docker / gVisor 容器隔离。
- **费用统计**：CLI 与 `summary.json` 中的费用按 `config/settings.py` 可配置单价估算，仅作预算参考，不替代账单。
- **DPO 采集取舍**：门禁优先保证 **Precision（低脏数据率）**，宁可诚实打平也不制造低信噪比偏好对。

---

## 项目结构（精简 13 个核心模块）

```text
MLangChain/
├── config/settings.py           # Pydantic v2 配置（DeepSeek 优先）
├── main.py                      # 统一 CLI（单条 / 批量 / 交互式）
├── scripts/run_ablation.py      # 独立 Ground-Truth 对拍的 3 组消融脚本
├── docs/assets/                 # 架构图、代码验证防线、LSH 曲线与消融对比图
├── data/input/                  # 种子任务示例
├── src/
│   ├── schemas.py               # SFTExample / DPOPair / ChecklistItem / UsageStats
│   ├── llm/deepseek_client.py   # DeepSeek 异步客户端（reasoner 预算自适应、双 CA TLS、缓存计费）
│   ├── core/
│   │   ├── json_parser.py       # 无 eval() 安全 JSON 解析器
│   │   ├── task_classifier.py   # 0-LLM 规则任务路由（CODE / REASONING / GENERAL）
│   │   ├── code_sandbox.py      # AST 安全策略 + 黑盒存根 + 隔离多用例沙箱
│   │   ├── test_generator.py    # 黑盒三层对抗/对拍生成器 + 按需 0/K TestAuditor
│   │   ├── deduplicator.py      # MinHash + LSH 近似去重
│   │   └── exporters.py         # messages / sharegpt / alpaca / DPO 导出
│   ├── agents/
│   │   ├── generator.py         # 正交策略 Best-of-N 生成器（支持 reasoner 纯净 <think>）
│   │   ├── pairwise_judge.py    # 正反序位置偏置校验成对裁判
│   │   ├── critic.py            # 沙箱验证 + 首轮冻结 Checklist 确定性评审
│   │   └── refiner.py           # 基于结构化修改指南的微创优化器
│   ├── graph/workflow.py        # 精简 4 节点 LangGraph 闭环状态机
│   └── pipeline/batch_runner.py # 异步限流并发 + 断点续传 + MinHash 去重引擎
└── tests/                       # 21 项离线 pytest 回归测试套件
```

# MLangChain v3.0 — DeepSeek-Native Synthetic SFT & DPO Data Engine

一个轻量化、可扩展、原生面向 **DeepSeek** 的多智能体大模型后训练数据合成引擎。单条流水线即可同步产出经过校验的高质量 **SFT 指令数据**（支持 OpenAI `messages` / ShareGPT / Alpaca 以及 `deepseek-reasoner` 的 `<think>` 推理蒸馏格式）与 **DPO / ORPO 偏好对数据**（`chosen` / `rejected`）。

> 无需昂贵的第三方搜索 API（已彻底移除 Tavily 依赖），通过**确定性沙箱执行验证 + 反长度偏置评审 + 正反序位置偏置校验 + 可选本地 BM25 文档知识注入**保障数据真实性与信息密度。

---

## 系统架构

![MLangChain v3.0 端到端闭环架构](docs/assets/architecture_pipeline.png)

> 整体数据流：`TaskClassifier` → `InstructionEvolver`（Evol-Instruct 预进化）→ `GeneratorAgent`（正交策略 Best-of-N）→ 按任务分流（`CODE` 先走黑盒沙箱客观决胜，非 `CODE` 走正反序 `PairwiseJudge`）→ `CriticAgent`（首轮冻结 5 项原子 Checklist 确定性算分）⇄ `TrackProgress`（单调最佳版本与评审同步回滚）⇄ `RefinerAgent` → `Finalize` 同步导出 **SFT** 与 **DPO**。

<details>
<summary>展开查看 Mermaid 文本流程图</summary>

```mermaid
flowchart LR
    Seed["种子主题 / 本地知识库 (可选 BM25)"] --> Cls["TaskClassifier\n规则优先 + LLM 兜底"]
    Cls --> Evo["InstructionEvolver\nEvol-Instruct 预进化"]
    Evo --> Gen["GeneratorAgent\n异步 Best-of-N 采样"]
    Gen -->|"CODE & N >= 2"| ExecSel["Execution-Guided Best-of-N\n全候选沙箱对抗/暴力对拍单测"]
    ExecSel -->|"通过率分出胜负 (省裁判费)"| Critic
    ExecSel -.->|"通过 vs 失败 (零噪声客观对)"| DPO[("DPO 偏好对\ndpo_pairs.jsonl")]
    ExecSel -->|"同分平局"| Judge
    Gen -->|"非CODE & N >= 2"| Judge["PairwiseJudge\n正反序 A/B 位置偏置校验"]
    Gen -->|"N = 1"| Critic
    Judge -->|"胜者"| Critic["CriticAgent\nCODE: 复用/复测沙箱单测+语义\n非CODE: 反注水多维 Rubric"]
    Judge -.->|"位置一致且分差达标"| DPO

    Critic --> Track["TrackProgress\n单调最佳版本追踪 / 早停 / 回滚"]
    Track -->|"未达标且未停滞"| Refiner["RefinerAgent\n微创式精准修复"]
    Refiner --> Critic
    Track -->|"达标 / 停滞 / 达上限"| Final["Finalize\n输出最佳版本 + 采集优化对比对"]

    Final --> SFT[("SFT 数据集\nmessages / sharegpt / alpaca")]
    Final -.->|"迭代提分 >= margin"| DPO
```

</details>

---

## 核心设计特点

1. **真正闭环的评估-优化状态机（LangGraph）**
   - `Refiner` 修改后的草稿直接回流给 `Critic` 复评，杜绝重新生成覆盖优化成果。
   - **单调最佳版本保护（Monotonic Best-Draft）**：每轮追踪历史最高分草稿，若某轮优化导致退化则自动回滚，最终始终输出全程最优版本。
   - **纯函数路由与停滞早停**：所有状态更新集中在节点内完成；达到质量阈值或连续停滞时立即停止，节省 API 成本。

2. **执行驱动的 Best-of-N + 黑盒对抗/暴力对拍单测（RLVR 思路）**
   - **严格黑盒三层测试套件**（[test_generator.py](src/core/test_generator.py) + [code_sandbox.py](src/core/code_sandbox.py)）：仅向测试生成器暴露 AST 提取的公开接口存根（剥离实现体、私有属性及未要求的 `__len__` 等 dunder），杜绝测试用例过拟合某个候选的内部实现；生成 `functional` + `edge` + `oracle`（固定随机种子暴力对拍）三层独立用例，在纵深防御沙箱内单进程分用例执行。
   - **失败归因与按需 `TestAuditor`**：自动区分真实逻辑失败（`logic_fail`）与接口不匹配（`interface_mismatch`）；在同签名多候选并行验证中，仅当某用例 `0/K` 全军覆没时触发一次轻量 `TestAuditor` 复核——判定为测试写错（`test_bug`）则隔离防误杀，判定为共同盲区（`common_bug`）则保留并交给 `Refiner` 集中攻破。
   - **策略多样性 Best-of-N + 零噪声 DPO 门禁**：Best-of-N 为不同候选注入正交解题策略（降低同源错误相关性），`CODE` 任务先跑完同套黑盒沙箱测试——仅当胜者逻辑全过且败者存在真实 `logic_fail` 时才产出客观的 `execution_verified` DPO 偏好对；若各候选均通过则诚实回落给带正反序校验的 `PairwiseJudge` 决胜。
   - **实例级冻结 Checklist 确定性计分**：`Critic` 首轮针对每条样本拟定 5 条原子检查项（2 核心 + 3 标准，仅判 `pass / partial / fail`），由 Python 确定性加权算分（核心项失败硬压分 ≤7.2）；后续迭代**严格冻结沿用首轮同一套检查项**，避免多轮复评时裁判临时换尺子（Moving Goalpost），保证迭代分数与 DPO 分差严格可比；同时支持异构模型交叉评审（如 `--model deepseek-chat --critic-model deepseek-reasoner`）。

![四层代码可验证防线与零噪声 DPO 门禁](docs/assets/code_verification_shield.png)

3. **一套流程同时产出 SFT 与 DPO 偏好数据**
   - **Best-of-N 位置偏置校验**：成对评审支持 A/B 与 B/A 正反序双向检验；仅当正反序结论一致且分差达标时才采集为高质量 `(chosen, rejected)` 偏好对，自动过滤位置偏置噪声。
   - **迭代轨迹采集**：当 `Refiner` 将草稿显著提分（默认分差 ≥ 0.8）时，自动将最优稿与较弱初稿配对写入 `dpo_pairs.jsonl`。

4. **原生适配 DeepSeek 特性与低成本工程化**
   - 原生支持 `deepseek-chat` 与 `deepseek-reasoner`（自动捕获 `reasoning_content` 并按需封装为 `<think>...</think>` 推理蒸馏样本），同时兼容任意 OpenAI 协议接口（自定义 `DEEPSEEK_BASE_URL` 即可切换本地 vLLM / Ollama）。
   - 精确统计 `prompt_cache_hit_tokens`（前缀缓存命中率）与分任务预估费用（CNY）。
   - **批量异步流水线**：`asyncio.Semaphore` 限流并发 + JSONL 逐条落盘断点续传（`checkpoint.jsonl`，跳过成功任务、自动重跑失败任务）+ 纯 Python **MinHash + LSH** 近似去重（3-gram Shingling，`num_perm=64, bands=16, rows=4`，在阈值 $s=0.80$ 下理论召回率 $99.98\%$，桶碰撞后二次精确 Jaccard 校验保证零误杀）。
   - **零成本本地知识注入**：通过 `--knowledge-dir` 指定本地 `.md`/`.txt` 目录，使用轻量 BM25 检索注入参考上下文。

![MinHash-LSH 理论召回曲线与异步断点续传流水线](docs/assets/lsh_and_batch_engine.png)

---

## 快速开始

### 1. 安装依赖（推荐使用 `uv`）

```bash
# 方式 A：使用 uv（推荐）
uv venv .venv --python 3.10
source .venv/bin/activate
uv pip install -e ".[dev]"

# 方式 B：使用 pip
pip install -r requirements.txt
```

### 2. 配置 DeepSeek API Key

```bash
cp .env.example .env
# 编辑 .env，填入你的 DEEPSEEK_API_KEY
```

### 3. 运行示例

```bash
# 单条合成并导出 SFT + DPO
python main.py -t "用 Python 实现一个支持 O(1) get/put 的 LRU 缓存" -o data/output/demo

# 使用 deepseek-reasoner 生成带 <think> 推理链的蒸馏样本
python main.py -t "证明多头注意力中点积除以 sqrt(d_k) 的方差稳定性" --model deepseek-reasoner

# 异构交叉评审（deepseek-chat 生成 + deepseek-reasoner 严格 Checklist 审查，缓解自评偏置）
python main.py -t "用 Python 实现支持 O(1) get/put 的 LRU 缓存" --model deepseek-chat --critic-model deepseek-reasoner

# 批量异步合成（默认开启断点续传、MinHash 去重、SFT+DPO 同步导出）
python main.py -i data/input/sample_tasks.txt -o data/output/batch_v1 \
  --formats messages,sharegpt,alpaca --concurrency 4 --best-of-n 2

# 结合本地文档目录做零成本领域知识注入（无需联网搜索 API）
python main.py -i data/input/sample_tasks.txt -o data/output/grounded --knowledge-dir ./docs

# 交互式终端
python main.py
```

---

## 导出文件说明

批量运行完成后，输出目录会生成以下文件：

| 文件 | 说明 |
|---|---|
| `sft_messages.jsonl` | OpenAI / LLaMA-Factory 标准对话格式（`{"messages": [...]}`） |
| `sft_sharegpt.jsonl` | ShareGPT 格式（`{"conversations": [...]}`） |
| `sft_alpaca.jsonl` | Alpaca 格式（`{"instruction", "input", "output"}`） |
| `dpo_pairs.jsonl` | 自动采集的 DPO / ORPO 偏好对（`{"prompt", "chosen", "rejected", "metadata"}`） |
| `checkpoint.jsonl` | 逐条落盘的断点续传记录（中断重跑自动跳过已完成任务） |
| `audit_records.jsonl` | 包含每轮评分轨迹、沙箱日志、Token 消耗的完整审计记录 |
| `summary.json` | 批量入库率、去重统计、缓存命中率与预估费用汇总 |

---

## 离线单元测试（零 API 消耗）

所有核心模块均配备基于 `FakeDeepSeekClient` 的确定性离线测试，无需 API Key 即可完整验证状态机、冻结评分标准、沙箱安全、去重与断点续传逻辑：

```bash
pytest -v
```

---

## 安全边界与设计假设

- **沙箱边界**：`CodeSandbox` 采用 AST 静态策略拦截 + 独立临时目录 + 清除宿主机环境变量 + POSIX `RLIMIT`（CPU / 内存 / 禁止写文件 / 句柄上限），适用于单机验证 LLM 生成的算法代码；若部署至多租户不可信代码生产环境，建议外层叠加容器或微虚拟机隔离（如 Docker / gVisor）。
- **费用统计**：CLI 与 `summary.json` 中的人民币费用基于 `config/settings.py` 内可配置单价按 Token 与前缀缓存命中率估算，仅作预算参考，不替代服务商账单。
- **验证精度取舍**：当 `0/K` 全败用例触发 `TestAuditor` 仍存在模型误判风险时，DPO 采集门禁优先保证 **Precision（低脏数据率）**，仅在同套黑盒测试下存在明确逻辑失败且胜者通过验证时才产出 `execution_verified` 偏好对。

---

## 项目结构

```text
MLangChain/
├── config/settings.py           # Pydantic v2 配置管理（DeepSeek 优先）
├── main.py                      # 统一 CLI（单条 / 批量 / 交互式）
├── pyproject.toml               # 项目元数据与 pytest 配置
├── docs/assets/                 # 系统架构、代码验证防线与 LSH/批处理图表
├── data/input/                  # 种子任务示例
├── src/
│   ├── schemas.py               # SFTExample / DPOPair / CritiqueResult / UsageStats
│   ├── llm/deepseek_client.py   # DeepSeek 异步客户端（重试、JSON 修复、缓存计费、reasoner 支持）
│   ├── core/
│   │   ├── json_parser.py       # 无 eval() 的确定性安全 JSON 解析器
│   │   ├── task_classifier.py   # 规则优先 + LLM 兜底的任务分类器
│   │   ├── grading_criteria.py  # 分类型反注水评分标准（Anti-Slop Rubrics）
│   │   ├── complexity_evolver.py# Evol-Instruct 预进化模块
│   │   ├── code_sandbox.py      # AST 安全策略 + 隔离资源受限多用例子进程沙箱
│   │   ├── test_generator.py    # 对抗边界 + 暴力对拍 (Differential Oracle) 测试生成器
│   │   ├── local_context.py     # 零依赖纯 Python BM25 本地文档检索
│   │   ├── deduplicator.py      # MinHash + LSH 近似去重
│   │   └── exporters.py         # messages / sharegpt / alpaca / DPO 多格式导出
│   ├── agents/
│   │   ├── generator.py         # 任务感知异步 Best-of-N 生成器
│   │   ├── pairwise_judge.py    # 正反序位置偏置校验成对裁判
│   │   ├── critic.py            # 沙箱验证 + 语义多维评审
│   │   └── refiner.py           # 基于结构化修改指南的微创优化器
│   ├── graph/workflow.py        # LangGraph 闭环状态机
│   └── pipeline/batch_runner.py # 异步并发 + 断点续传 + 去重批处理引擎
└── tests/                       # 全链路离线 pytest 测试套件
```

# 工业网关双 Agent 系统架构

[返回项目首页](../README.md)

用户查完 C3 的点容量，接着问“那 C4 呢？”时，**接待 Agent 从对话中找回“点容量”，文档专家从分级表中查到 C4 的上下界**。两次提问共用同一个文档索引，每次检索使用各自的问题。

## 系统总图

实线表示处理顺序。虚线表示读取已有数据，包括磁盘上的知识库和当前会话的记忆。图中展示正常问答路径，检索失败和回答重试见下方的专家流程图。

```mermaid
flowchart TB
    subgraph live["在线问答 · LangGraph 父图与两个子图"]
        U(["用户提问"]) --> P["主程序 · 初始化父图状态"]
        P --> R["接待 Agent · 理解需求"]
        R -->|技术需求明确| H["父图交接 · 组装专家请求"]
        H --> Q["文档专家 · 准备检索"]
        Q --> S["BGE-M3 编码问题并检索"]
        S --> A["筛选证据、生成回答并校验"]
        A --> O["主程序展示回答及引用"]
        R -->|直接回复或追问| O
        O --> M["保存对话，按需更新摘要"]
        M -.->|下轮带入记忆| P
    end
    subgraph build["离线建库 · 先于问答执行"]
        F["PDF · 提取文本和表格"] --> C["核对并整理 Markdown"]
        C --> T["按章节和段落分块"]
        T --> V["BGE-M3 编码标题和正文"]
        V --> DB[("Chroma 持久化索引")]
    end
    DB -.->|原文与来源| S
    classDef entry fill:#163E55,stroke:#163E55,color:#FFFFFF
    classDef state fill:#E5F6F0,stroke:#267568,color:#184A40
    classDef step fill:#EAF3FB,stroke:#42769C,color:#163854
    classDef data fill:#FFF4DA,stroke:#AF752B,color:#643F12
    class U,O entry
    class R,Q,A state
    class P,H,S,F,C,T,V step
    class DB,M data
    style live fill:#F8FBFE,stroke:#A9BDD0,color:#173B51
    style build fill:#F7FBFA,stroke:#98BFB7,color:#174A41
```

## 离线建库

建库在用户提问前独立执行。把文档处理放在这个阶段，可以提前核对表格，也能避免每次提问都重新解析 PDF、计算全部文档向量。生成向量需要访问硅基流动接口。

| 步骤 | 处理内容 | 代码与数据 |
|---|---|---|
| 提取与核对 | 用 PyMuPDF 提取正文和表格。提取脚本输出实验稿，核对表头、各行数值和页码后再整理成建库用的 Markdown。 | [提取脚本](../knowledge/pdf_extract.py) · [正式整理稿](industrial_gateway_clean.md) |
| 切分和标记 | 先分章节，再组合完整段落，目标为每块 200 个字符。尽量保留相邻的表名和表格，并附上文本块 ID、文件名、页码和章节。 | [分块规则](../knowledge/chunking.py) · [构造文本块](../knowledge/chroma_store.py) |
| 编码与保存 | 用 BGE-M3 编码“章节标题 + 正文”，通过 `upsert` 写入向量、原始正文和来源。 | [向量化](../knowledge/embeddings.py) · [持久化索引](../knowledge/chroma_store.py) |

正式问答使用 `chroma_db/` 下的 `gateway_docs_title_v1` 集合。首次建库可在项目根目录运行 `python knowledge/chroma_store.py`。已有可用索引时，直接运行 `python main.py`。如果修订文档，应同步更新索引，检查已删或改号的旧块。换用其他向量模型时，应重新编码文档，保持查询与文档使用同一模型。

## 在线问答与会话记忆

[程序入口](../main.py)启动[主循环与 LangGraph 父图](../multi_agent.py)。程序复用编译好的图，每次输入一个问题就初始化一份 `MultiAgentState`。接待和专家子图各自维护内部状态，父图按需传入参数并取回结果。

[接待 Agent](../reception_agent.py)、[文档专家](../expert_agent.py)和[摘要模块](../memory.py)共用 [DeepSeek 调用函数](../core/llm.py)，分别处理需求识别、证据问答和历史压缩。模型调用的 Token、耗时和估算费用由[用量统计模块](../usage_stats.py)记录。

| 阶段 | 以“那 C4 呢？”为例 | 关键数据 |
|---|---|---|
| [接待](../reception_graph.py) | 根据近期对话和累计摘要，识别用户在继续问点容量，并把等级换成 C4。 | `ReceptionResult` 中的主题、等级、是否追问和补全问题 |
| [交接](../expert_agent.py) | 父图调用 `build_expert_request()`，保留原话，同时传入“C4 级工业网关的点容量是多少？”这一完整问题。交接不额外调用模型。 | `ExpertRequest` 包含 `original_question`、`rewritten_query`、`topic`、`level` |
| [专家](../expert_graph.py) | 等级与主题匹配，专家选择重排模式，在查询中加入“点容量性能分级 NC”。根据第 8 页表 1 得到 `5000 < NC ≤ 10000`。 | `retrieval_query` 用于检索，`ExpertAnswer` 和 `sources` 用于回答和追溯 |
| [更新记忆](../memory.py) | 父图返回后，主程序展示回答，保存原话“那 C4 呢？”和最终回复，按需压缩较早的问答。 | `history` 用于回看，`recent_history` 和 `summary` 供下轮接待使用 |

**哪些问题会提前结束？** 问候和超出范围的问题由接待直接回复。缺少必要信息时，接待先追问，例如“请问您想了解哪个等级的点容量？”。这些分支都跳过专家。若已连续追问两次仍需澄清，程序提示用户完整描述需求，并重置计数。

**为什么到达 `END` 后还能接着聊？** `END` 只结束一轮图调用。主循环保留更新后的追问计数，调用 `update_memory()` 把追问也写进对话。默认未压缩对话满 6 轮时，系统把较早的 3 轮并入摘要，保留最近 3 轮原文。摘要生成失败时保留旧摘要与尚未压缩的原文。接待或交接失败时，父图直接返回错误，主循环跳过记忆更新。

## 专家检索与回答校验

[检索模块](../retrieval.py)按问题类型使用两种策略。普通定义问题直接取向量排名前 3 条。指定等级、比较参数或询问分级时，先召回最多 10 条，再由 [BGE-Reranker-v2-M3](../knowledge/rerank.py) 选出最多 3 条。图中数量采用[当前默认配置](../config.py)。

```mermaid
flowchart TB
    K["向量检索 · 上限 3 或 10 条"] --> V{"召回结果"}
    V -->|检索失败| N["返回检索错误"]
    V -->|结果为空| I["直接返回资料不足"]
    V -->|重排模式有候选| B["BGE 重排序"]
    B -->|成功| D["取重排前 3 条"]
    B -->|请求异常或无结果| F["降级 · 取原排名前 3 条"]
    V -->|向量模式有候选| E["检查目标表格并按需恢复"]
    D --> E
    F --> E
    E --> C["按最终资料顺序编号"]
    C --> A["生成结构化回答"]
    A --> T{"校验是否通过"}
    T -->|通过| S["提取实际引用的来源"]
    T -->|首次失败| X["带上错误原因，复用原资料"]
    X --> A
    T -->|再次失败| Z["返回错误"]
    classDef ok fill:#E5F6F0,stroke:#267568,color:#184A40
    classDef step fill:#EAF3FB,stroke:#42769C,color:#163854
    classDef warn fill:#FFF4DA,stroke:#AF752B,color:#643F12
    classDef fail fill:#FCE9E5,stroke:#B85943,color:#773324
    class K,V,B,D,C,A step
    class E,S ok
    class F,T,X,I warn
    class N,Z fail
```

| 情况 | 系统如何处理 | 调试时看什么 |
|---|---|---|
| 向量检索失败 | 返回错误，主程序不记录本轮问答。 | `error` |
| 检索成功但候选为空 | Python 直接构造 `insufficient`，跳过专家模型调用。 | `answer_status`、`missing_information` |
| 重排请求失败或没有有效结果 | 按向量原排名保留前 3 条，记录降级原因。 | `actual_mode`、`fallback_used`、`fallback_reason` |
| 目标表格被排除 | 等级与技术主题匹配时，检查原候选。若找到目标行，将包含表格的文本块置于首位，保留原前两条并重新编号。 | `evidence_recovered` |
| 回答结构或引用不合规 | 将错误原因交给生成节点，沿用同一批资料再生成一次。仍未通过则返回错误。 | `retry_count`、`error` |

[上下文格式化函数](../core/context.py)从 1 开始给最终资料编号。[专家校验函数](../expert_agent.py)检查正文引用、编号范围、回答状态和缺失信息是否一致。若本轮表 1 排在第二位，正文中的 `[资料2]` 对应 `documents[1]`，通过文本块 ID `gateway_p8_s7.2_c01` 可定位到第 8 页第 7.2 节。编号校验通过后，仍需对照原文核实数值和不等号。

**回答能覆盖多少需求？** 单问 C4 点容量且命中表格时可以完整回答（`complete`）。同时问售价而资料只支持点容量时，回答已知部分并列出缺失的售价（`partial`）。即使检索到了相关文本，若仍缺少回答核心问题的依据，专家也可以返回 `insufficient`。此时校验通过后程序统一给出无引用的拒答，并保留缺失信息。

## 对照终端走一遍

启动问答后依次输入以下内容。可用 `/debug` 对照路由和检索信息，具体措辞与资料编号可能随本轮结果变化。

```text
/debug
我想了解某个等级的点容量。
C3
那 C4 呢？
/history
```

第一轮应先询问等级。第二轮应补全 C3 点容量问题并引用分级表。第三轮应保留点容量主题，把等级改为 C4。最后可用 `/history` 核对系统保存的是用户原话和实际回复。诊断时先检查接待补全的问题，再看实际检索策略、表格恢复标记和引用来源。

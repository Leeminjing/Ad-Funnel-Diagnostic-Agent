# 广告链路诊断 Agent 最终技术方案

**最终选型：Python 3.12 + FastAPI/Pydantic + Temporal + PostgreSQL + OpenSearch。** 编排 Agent、链路诊断 Agent 和 Auto Research Agent 直接调用 **DeepSeek 官方 API**，模型为 **DeepSeek V4.1 Flash**，模型 ID 为 `deepseek-flash`。知识库向量化用 **Qwen3-Embedding-4B**，数据分析用 **pandas/SciPy**，线上观测用 **OpenTelemetry/Prometheus**。 [DeepSeek API 模型文档](https://api-docs.deepseek.com/quick_start/pricing/)

## 分层图

| 原图节点 | 技术选型与职责 |
|---|---|
| **接入层** | **FastAPI + Pydantic** 接收监控告警、研发提问、模型迭代需求，将目标与范围转成统一的任务输入。 [FastAPI 请求校验](https://fastapi.tiangolo.com/tutorial/body/) |
| **编排 Agent** | **Python + Temporal Python SDK + DeepSeek V4.1 Flash**。LLM 理解目标、拆解任务、校验证据，输出经 Pydantic 校验的结构化计划。Temporal 按计划分派链路排查或模型研究，负责并行执行、分支和持久等待。LLM、数据库和平台调用放在 Temporal Activity。 [Temporal Activity](https://docs.temporal.io/activities) · [DeepSeek JSON 输出](https://api-docs.deepseek.com/zh-cn/guides/json_mode/) |
| **链路诊断 Agent** | **Python + LLM 工具调用 + pandas**。通过工具网关分别检查**召回、粗排、精排、混排、流量策略、客户策略、出价、自动化**，查询指标切片和链路追踪，检索相关知识，定位异常并交叉验证归因。 [DeepSeek 工具调用](https://api-docs.deepseek.com/zh-cn/guides/tool_calls/) · [pandas 分组分析](https://pandas.pydata.org/docs/user_guide/groupby.html) |
| **Auto Research Agent** | **Python + pandas/SciPy + DeepSeek V4.1 Flash**。读取数据、文献与历史实验，依次完成数据分析、调研、假设生成、实验设计和效果总结。按实验平台的统计口径分析对照数据。 [SciPy 统计方法](https://docs.scipy.org/doc/scipy/reference/stats.html) |
| **任务与产物层** | **PostgreSQL** 保存 Agent 任务的 `task_id`、目标、范围、状态。证据项与实验单各通过外键关联任务，均为 **0 到多项**。证据项保存指标切片、链路追踪、知识引用。实验单保存假设、分桶、指标、停止条件。任务报告保存归因、证据强度、建议和实验结果，`UNIQUE(task_id)` 限制最多一份，归档事务核验报告存在，落实归档时**恰好一份**。 [PostgreSQL 约束](https://www.postgresql.org/docs/current/ddl-constraints.html) · [事务](https://www.postgresql.org/docs/current/tutorial-transactions.html) |
| **工具网关** | **Python 类型化适配器**分别接入**广告推荐系统、实验平台、内部研发工具**。查询与取证默认只读。网关逐次校验调用权限，对实验启动、处置和回滚校验审批范围，并按 `task_id` 记录调用者、操作及结果。审计记录存 PostgreSQL。 |
| **算法知识库与 RAG** | **Python + PostgreSQL + Qwen3-Embedding-4B + OpenSearch**。采集推广搜文档、案例、文献和复盘，完成清洗、切分、来源与版本登记，再建立关键词和向量混合索引。检索返回可引用的原文片段及版本。用标注查询集评测实际检索结果的 Recall@K、nDCG@K，再通过索引别名发布知识版本。 [嵌入模型](https://huggingface.co/Qwen/Qwen3-Embedding-4B) · [混合检索](https://docs.opensearch.org/latest/vector-search/ai-search/hybrid-search/index/) · [索引别名](https://docs.opensearch.org/latest/api-reference/alias/aliases-api/) |
| **评测层** | **Python 评测任务 + PostgreSQL + OpenTelemetry/Prometheus**。按 `task_id` 抽样任务报告与执行轨迹，使用留存的输入及工具结果做历史案例回放，结合人工复核和线上监控。**任务完成质量**看报告及证据是否齐全，**诊断准确率**看归因与复核结论的一致率，**推理效率**看模型耗时与调用量，**系统稳定性**看任务和工具失败率。复核样本用于验证编排、检索和工具变更后的效果。 [OpenTelemetry Python](https://opentelemetry.io/docs/languages/python/) · [Prometheus 指标类型](https://prometheus.io/docs/concepts/metric_types/) |

## 生命周期图

| 原图状态或分支 | 如何执行 |
|---|---|
| **三类入口 → 已受理 → 分析中** | FastAPI 接收任务，编排 Agent 在已受理阶段确定时间窗、指标和对照。进入分析后，Temporal 并行调度链路诊断 Agent 取证和 Auto Research Agent 分析模型基线，汇合后交叉验证。 |
| **证据不足或只需建议 → 任务报告** | Temporal 根据经校验的证据与任务目标选择原图分支。证据不足时报告标明证据缺口及待补数据。只需建议时报告给出归因、证据强度和建议。 |
| **需实验验证或自动处置 → 待审批** | Auto Research Agent 通过调研形成假设、设计对照实验，写出实验单。编排 Agent 生成处置方案，写明处置范围和回滚条件。Temporal 持久等待授权人的审批，通过 Workflow Update 接收绑定 `task_id`、单据类型、ID、版本及范围的结果。 [Temporal 审批等待与消息](https://docs.temporal.io/develop/python/workflows/message-passing) |
| **批准实验单 → 运行中 → 已完成** | 工具网关复验授权并调用**既有实验平台**。实验平台负责对照分流、核心与护栏指标采集及按停止条件结束。Auto Research Agent 读取结果，总结效果与适用范围，再写入任务报告。 |
| **批准处置方案 → 已执行 → 任务报告** | 工具网关复验授权，调用既有平台执行变更并监测指标。护栏触发时调用平台回滚接口，将执行和回滚结果写入任务报告。 |
| **未批准 → 保留建议 → 任务报告** | 收到未批准的审批结果后，Temporal 进入报告分支并保留对应建议。尚未收到决定的单据继续处于待审批。 |
| **任务报告已生成 → Agent 任务已归档** | 先按 `task_id` 生成并保存唯一报告，记录归因、证据强度、建议、实验或处置结果，以及适用的待补数据。随后由 PostgreSQL 事务核验该任务的报告和关联产物，保存证据项、实验单及结果的关联，并提交归档状态。 |
| **评测与知识回流** | 人工复核后的案例进入 PostgreSQL 评测集。审核通过的结论进入算法知识库，走同一套采集、加工、检索评测和版本发布流程。 |

## 模型调用与平台接口

- **离线数据与评测。** PyArrow 分批读取 RecFlow Feather 并写入按日分区的 Parquet 快照，iPinYou 按竞价编号关联日志。既有工具网关装配只读取证适配器。D 组通过既有 Temporal 流程和 PostgreSQL 归档，A–C 组由评测层复用 DeepSeek 和适用的取证能力。对照运行绑定独立 OpenSearch 知识版本，冻结结果存于仓库外工作区。 [复现与口径](./docs/benchmark.md)

- **模型调用。** 三个 Agent 通过 Temporal Activity 请求 DeepSeek 官方 Chat Completions API，API 基地址为 `https://api.deepseek.com`，`model` 为 `deepseek-flash`。模型返回的工具调用交给工具网关执行，任务计划、实验单和报告由 Pydantic 校验。思考模式下进行多轮工具调用时，按 API 约定回传 `reasoning_content`。诊断准确率和推理时延用原有案例回放验证。 [DeepSeek API 接入](https://api-docs.deepseek.com/) · [思考模式与工具调用](https://api-docs.deepseek.com/zh-cn/guides/thinking_mode/)
- **持久化。** PostgreSQL 保存业务状态与产物，Temporal 用独立的 PostgreSQL 库保存工作流状态和历史。 [Temporal 持久化](https://docs.temporal.io/temporal-service/persistence)
- **平台接口。** 三套既有平台的接口契约尚未提供，实验分流与停止、线上变更与回滚都依赖其相应接口。实验启动、处置和回滚使用稳定操作标识，通过平台的幂等接口或可核验的执行状态处理重试。 [Temporal Activity 幂等性](https://docs.temporal.io/activities)

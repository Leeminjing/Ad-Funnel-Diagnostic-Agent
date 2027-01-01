# Ad Funnel Diagnostic Agent

广告漏斗诊断 Agent 项目。[系统分层图](./docs/architecture/system-layers.png)定义各层职责，[系统生命周期图](./docs/architecture/system-lifecycle.png)定义受理、诊断、审批、执行、归档与评测回流。[技术方案](./TECHNOLOGY.md)记录运行依赖和接口边界。

## 运行

真实数据离线模式使用 iPinYou 和 RecFlow。固定案例 `IPY-3358-001` 对照广告主 3358 的点击率、转化率和成本。运行四组对照实验及重复评分的命令见[离线评测](./docs/benchmark.md)，数据口径及进度见[数据说明](./docs/datasets.md)和[基准验收记录](./docs/benchmark-results.md)。

使用 Python 3.12 和 uv。准备 PostgreSQL、Temporal 和 OpenSearch。业务库与 Temporal 服务使用的库分别创建。应用启动时重放业务库迁移。OpenSearch 保存知识索引，首次向量化加载 Qwen3-Embedding-4B 权重。

根目录 `config.yaml` 使用如下结构。按实际部署填写 PostgreSQL、Temporal 和 OpenSearch 地址。三套既有平台的地址可留空。通过部署环境注入 `DEEPSEEK_API_KEY`。

```yaml
artifacts:
  postgres_dsn: postgresql://postgres@localhost:5432/ad_funnel
orchestration:
  temporal_address: localhost:7233
  temporal_namespace: default
knowledge:
  opensearch_url: http://localhost:9200
gateway:
  recommendation_url:
  experiment_url:
  engineering_url:
```

```console
uv sync --locked --python 3.12
uv run python -m ad_funnel
```

三套既有平台的请求契约、身份与审批、环境入口按当前决定留空。当前生产装配遇到依赖这些契约的请求时返回 503。验收用例在同一工具网关边界提供测试实现，覆盖授权、平台状态与可重试的稳定写操作标识。

API 用同一个任务入口接收 `monitoring_alert`、`engineering_question` 和 `model_iteration`。提交目标与范围后，接入层返回任务 UUID。已有调用方可继续通过 `Idempotency-Key` 传入重试标识。用 UUID 读取当前待审批单据和任务报告。同一任务有多份实验单时，审批入口按设计顺序处理每份单据，全部处理完生成一份报告。知识候选版本可先检索并标注相关片段，再评测和发布。人工复核认定可采纳的结论走相同的候选版本、检索评测和发布流程。历史回放用留存的工具结果检验当前诊断及检索，提供与人工归因的比较。

## 验证

```console
uv run pytest -m "not integration"
uv run pytest -m integration
```

集成检查使用下面的测试环境变量。测试创建并清理独立的业务库 schema，并为检索测试创建独立索引。

| 变量 | 用途 |
| --- | --- |
| `AD_FUNNEL_TEST_PG_DSN` | PostgreSQL 测试库连接，集成检查必需。 |
| `AD_FUNNEL_TEST_TEMPORAL_ADDRESS` | 可选的 Temporal 测试服务地址，省略时使用 SDK 的时间跳跃测试服务器。 |
| `AD_FUNNEL_TEST_SEARCH_URL` | OpenSearch 测试实例地址，知识库集成检查必需。 |

生命周期用例在 HTTP 入口提交任务，通过真实 Temporal 和 PostgreSQL 检查结果，使用测试身份、平台适配器和模型响应。知识用例使用真实 OpenSearch 与 PostgreSQL，通过确定性的测试向量检查检索、索引切换和知识回流。

## 项目规范

本地开发参考 Focus-flash 的业务决策、代码组织和验证流程。以下文件按参考项目惯例在本地维护。

- `AGENTS.md` 记录开发规范。
- `DecisionTree.md` 记录预计变更和现行业务场景。
- `DecisionTreeHistory.md` 归档已验收的变更。
- `ObjectNFunction.md` 记录领域对象和业务能力。
- `ToDo.md` 记录待办。
- `SKILL/` 存放代码放置与时序图技能。

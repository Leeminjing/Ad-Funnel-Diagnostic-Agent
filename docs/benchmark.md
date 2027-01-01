# 离线诊断与基准评测

在仓库根目录运行。按[数据说明](./datasets.md)放置原始日志，并在仓库外的数据工作区准备独立 PostgreSQL、Temporal 命名空间和 OpenSearch。工作区 `config.yaml` 使用 README 的现有格式。数据库名以 `ad_funnel_benchmark_` 开头，命名空间以 `ad-funnel-benchmark-` 开头，网关平台地址留空。提前创建数据库和命名空间。通过进程环境提供 `DEEPSEEK_API_KEY`。首次建立知识版本需要访问 Qwen 模型或已有模型缓存。

```powershell
uv sync --locked --python 3.12
uv run python -m ad_funnel.benchmark prepare --workspace C:/ad-funnel-data
uv run python -m ad_funnel.benchmark diagnose --workspace C:/ad-funnel-data --case-id IPY-3358-001
uv run python -m ad_funnel.benchmark run --workspace C:/ad-funnel-data
uv run python -m ad_funnel.benchmark score --workspace C:/ad-funnel-data
```

`prepare` 验证两套快照和 100 个预定义的案例条目。窗口由版本化条目中的种子和已校验的数据范围确定，拒绝同一范围内重叠的时间窗和无预期观测影响的干预。3358 使用独立的固定窗口。构造后的派生快照与只读输入分别存储。干预参数、标准根因和统计标准写入 `prepared/<version>/answers/`，只在预测冻结后打开。调试应使用独立数据工作区与不同原始请求。仓库中的快速测试只使用手工数据。

`industrial-v2` 预先汇总广告主的日志覆盖情况。竞价类案例要求相邻两个 5 分钟窗口都具有完整竞价分母，排除测试日志及无法匹配竞价的曝光。其余非固定广告案例使用相邻小时，RecFlow 使用相邻 15 秒。点击丢失和转化延迟只在当前窗口有对应事件时尝试注入。每个案例最终都从实际数据重算并独立对账。

## 对照组

| 组 | 诊断路径 |
| --- | --- |
| A | DeepSeek 和统一初始摘要 |
| B | A 的模型与摘要，加固定范围的只读取证 |
| C | B 的工具，加经过 Recall@5 和 nDCG@5 测试的固定知识版本 |
| D | 用同一个模型、案例和知识版本，走正常 HTTP 受理、Temporal、三个 Agent、网关及 PostgreSQL 归档 |

离线身份只允许提交指定案例和查询其指标、基线及追踪。编排把离线研判限制在建议和证据不足分支。每组独立执行三轮，运行编号包含创建时间和唯一后缀。中断后重新执行 `run` 会恢复同一工作区内的未冻结运行，并跳过已原子保存的记录。运行绑定提交、工作树摘要、数据版本和知识版本。完整冻结后再次执行 `run` 会生成新编号。 `score` 重新评分最新的冻结运行。

## 评分及结果

单根因使用 Top-1，所有确定根因案例计算 Recall@3，多根因单独计算集合 F1。历史案例用于指标核对。证据分检查冻结引用是否可追溯到预期指标，定性因果仍需人工复核。正确拒答需明确给出案例规定的缺口。失败保留在相应分母，误报率同时报告正常组任务失败数量。指标用独立计算的原始计数和成本对账。耗时及 Token 汇总来自模型和工具记录，缺失 usage 单独计数。Top-1 区间按案例聚类重采样，重复轮次报告波动。

`results/<run_id>/` 保存运行清单、冻结预测及其校验值、逐案评分、失败记录、汇总 JSON、比较 CSV 和 Markdown。成功完成的五个代表性 D 组历史案例另存 Markdown。单次 `diagnose` 的输入和结果在 `diagnoses/`。故障用例为受控回放，其派生观测用于检验诊断，不进入生产任务结论。

## 独立盲测与双版本对照

在同一个仓库外数据根目录依次准备历史、开发和正式盲测数据。`prepare --scenarios` 接受含 `version`、`cases` 的 YAML。盲测 ID 使用随机的 `B-` 加 16 位小写十六进制，案例定义含 `dataset`、`kind`、`seed` 和适用的 `interventions`。不同数据集保留各自固定窗口宽度。已准备案例的原始观测范围用于窗口排除。面对同源、同范围和同日的观测，比较时以该组为重采样单位。

每个盲测干预都须改变预期指标。多根因须逐项通过移除对应干预的反事实检查。`indistinguishable_policy` 表示两种策略起因产生同类可见观测，并归入证据不足类。发布正式规格前，按原始窗口、指标方向和可区分依据复核标签。正式规格和答案保存在仓库外，开发集和盲测集使用独立窗口。样本规模和费用上限根据开发集实测及配对检验功效确认。

```powershell
uv run python -m ad_funnel.benchmark prepare --workspace C:/ad-funnel-blind --scenarios C:/ad-funnel-specs/blind.yaml
uv run python -m ad_funnel.benchmark run --workspace C:/ad-funnel-pr1
uv run python -m ad_funnel.benchmark run --workspace C:/ad-funnel-optimized
uv run python -m ad_funnel.benchmark score --workspace C:/ad-funnel-optimized --baseline-workspace C:/ad-funnel-pr1
```

两个 `run` 在各自的检出目录和独立数据库、Temporal 命名空间执行，使用同一份准备后的快照及输入。同期 PR #1 对照检出 `3d6a7f1722beb4b4378378719045ab3b0a95db47`。两版的进程装配使用同一百炼模型地址、240 秒读取超时、12 个并发任务及同一份知识语料和查询集。旧版可直接读取盲测的案例和快照。评分需要两个目录中的独立答案、冻结清单与预测。保留旧版的工具审计库供同期评分补齐证据。新增预测在冻结文件中保存观测与审计引用。`score` 核对案例、答案、模型、知识及重复轮次。原始冻结运行 `20270101T031125105526Z-4c6b5d69` 使用不带 `--baseline-workspace` 的 `score` 按原规则单独复算。

盲测的新版同时执行 C-budget 和 D-budget。两组沿用 C、D 的工具权限与流程，共用每任务 80,000 Token 和 900 秒上限。请求前按上下文大小预留预算，并按模型返回的 usage 结算。提供方缺失 usage 时保留预留量。普通 A–D 组继续用于 PR #1 的同期配对。

主要指标为有证据 Top-1。首选根因须正确，支持记录须属于同一任务，并和实际窗口、指标值、观测方向及可支持的环节一致。只有历史元数据的引用记为无法核验。`paired_comparison.json` 给出预先声明的组间差值、按案例和来源范围聚类的 95% 区间、分层结果及 Holm 校正。阈值判定以正式盲测为准。`baseline_observations.jsonl` 保存旧版评分实际采用的观测，并在对照清单记录校验值。

## 验收命令

本次云端验收通过百炼的 OpenAI 兼容服务调用同一模型系列。生产装配的默认地址和模型保持不变。复现时在独立评测进程中指定授权工作空间的完整对话接口，确保密钥只发送到对应服务。以下示例沿用进程环境中的 `DEEPSEEK_API_KEY`，将占位地址替换为该工作空间的地址。

```python
from ad_funnel.agents.model import DeepSeek
from ad_funnel.benchmark.__main__ import main

if __name__ == "__main__":
    DeepSeek.endpoint = "https://<工作空间域名>/compatible-mode/v1/chat/completions"
    DeepSeek.model_id = "deepseek-v4.1-flash-1214"
    main()
```

将该脚本放在仓库外，使用仓库根目录作为工作目录并加入 Python 模块搜索路径。脚本接收同样的子命令和工作区参数。运行清单和单案输出记录实际模型 ID。恢复未完成的运行要求模型 ID 一致。云端 CPU 使用同一 Qwen 权重的 BF16 精度，进程内复用相同文本和查询模式的向量。

```powershell
uv run pytest -m "not integration and not real_data and not benchmark"
uv run pytest -m "integration and not real_data and not benchmark"
$env:AD_FUNNEL_REAL_DATA_WORKSPACE = 'C:/ad-funnel-data'
uv run pytest -m "real_data and not benchmark"
uv run pytest -m benchmark
```

集成组使用 README 中的 PostgreSQL 和 Temporal 测试变量。正式运行通道需要已准备的实际数据、固定版本的检索服务和模型访问。CI 快速组和集成组使用相同的 pytest 选择器。正式通道由有数据访问权限的自托管运行器手动启动。

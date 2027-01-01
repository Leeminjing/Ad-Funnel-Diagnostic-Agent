# 工业日志与快照

在仓库外创建数据工作区，保留发布方提供的文件结构。数据提供方允许的用途见各自发布页面。

| 数据集 | 本地位置 | 获取入口 |
| --- | --- | --- |
| iPinYou 第二、三赛季 | `raw/ipinyou/training2nd`、`training3rd`、`testing2nd`、`testing3rd` | [发布方下载与非商业使用说明](https://contest.ipinyou.com/) |
| RecFlow | `raw/recflow/all_stage/YYYY-MM-DD.feather`、`raw/recflow/realshow/YYYY-MM-DD.feather` | [发布方字段说明及手动下载](https://github.com/RecFlow-ICLR/RecFlow#download-the-data) |

iPinYou 外层压缩包解包一次即可。导入器读取发布版制表符文件，也支持内部 `.bz2` 和 `.gz`。测试日志携带附加点击计数和转化标记。预处理后的 CTR 训练 CSV 缺少完整的日志关联和竞价分母。RecFlow 只需两个匹配的 Feather 目录，跳过 pickle 文件。

本次验收从 [iPinYou 公开镜像](https://www.kaggle.com/datasets/lastsummer/ipinyou) 取得第二、三赛季的 63 个压缩日志，逐个对照包内 `files.md5`。从 [RecFlow 公开镜像](https://huggingface.co/datasets/qi6776/Recflow/tree/main/recflow) 取得 2024-01-13、14 两天的 `all_stage` 和 `realshow.tar.gz`，对照 LFS SHA-256 后只使用同期的两份曝光表。复现实验时保持日期和相对路径一致。该子集含 30,306,011 条阶段记录和 2,134,134 条曝光记录，连接去重后有 30,305,986 条请求与候选组合。

## 指标口径

- iPinYou 以广告主、竞价编号和发布划分关联事件。同一编号下的竞价和曝光按时刻、匿名用户区分，按各自时间顺序配对，避免多对多连接放大行数。点击和转化按关联键标记到对应曝光，无法关联到曝光的记录只进入质量统计。时间为 UTC+8 发布时刻，查询以带时区的半开区间表示。
- 拍卖成交价以发布数据的 RMB/CPM 计，除以 1000 得到单次曝光花费。总花费按曝光加总。CTR 为点击曝光数除以曝光数，CVR 为转化曝光数除以点击曝光数。CPM、CPC、CPA 分别以曝光、点击曝光、转化曝光为分母。缺少分母的指标返回缺失原因。
- 胜率仅在竞价记录可与观测曝光核对且窗口没有混入测试日志时返回。数据准备使用完整发布文件。局部截取文件即使仍有匹配竞价，也无法由导入器证明失败竞价已全部保留。
- CTR 按原始分子和分母聚合。对同时存在的分组使用对称结构贡献和组内效果贡献。新增或消失分组的加权贡献单独计算。
- RecFlow 按天以 `request_id` 和 `video_id` 连接两个发布表。发布的 Feather 文件中，重排负例字段为 `final_neg`，读取时与文档的 `rerank_neg` 统一。阶段标记描述抽样候选，曝光和反馈用 `realshow` 表确认。系统只返回可观测计数和反馈率，并说明缺失的完整候选范围及模型版本。
- 对两套观察性发布日志，用户或请求间的独立抽样条件无法从这些取证字段确认。诊断输出标注这一限制，避免将抽样或观察频率解释为显著性或因果效应。
- 两个数据集的请求、用户及候选标识各自独立。输出的时序追踪是有上限的取证样本。

## 快照完整性

`prepare` 对输入文件计算 SHA-256，分批规范化，并按 UTC 日期发布 Parquet 分区。iPinYou 使用竞价编号分片以跨日报关联事件，RecFlow 逐发布日对齐两表。清洗及指标规则版本、文件哈希、覆盖起止时间、记录数和关联缺口写入 `snapshots/<version>/manifest.json`。原始快照和已发布快照可并存，失败的准备不替换当前案例集。

3358 的固定验收按 UTC+8 对比 2013 年 6 月 6–12 日和 6 月 13–15 日。论文表 3 可用于核对公开版本的曝光、点击、转化和价格口径。论文数字只用于测试对账。不同发布划分、按曝光去重和原始事件可用性都可能造成差异。[原始字段与抽样限制](https://contest.ipinyou.com/ipinyou-dataset.pdf) · [论文表 3](https://arxiv.org/pdf/1407.7073#page=4)

测试日志同一曝光可带多次点击。诊断主指标按有点击的曝光数计算。为复核论文，`statistics.test_click_count_basis` 另给出纯测试窗口按原始点击次数计算的 CTR、CVR 和 CPC。受控回放移除点击或屏蔽证据时，不返回被移除的点击信息。

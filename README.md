> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# snowplow_route_feats

公路除雪车作业推荐特征升版兼容与气象断流基线兜底引擎（Python 3.11 纯标准库）。

## 核心能力

- **时序截断与传感器哨兵隔离 (`plow_stream_guard`)**：按 `obs_ts <= infer_ts` 严格截断未来融雪反馈与事故标签，隔离 `-999`、`SENSOR_ERR`、`NaN`/`Inf` 等缺失读数并保留原始缺失掩码。
- **跨代特征契约桥接 (`salt_schema_bridge`)**：统一 `v1` / `v2` / `v3` 融雪剂撒布量（`kg/km` ↔ `g/m2`）与路面冰膜厚度（`cm` ↔ `mm`）换算与等频分箱，支持配置指纹变更自动失效重算。
- **单趟稳健路段统计 (`corridor_welford_stat`)**：采用 Welford 在线算法计算路段湿度、坡度与高程标准化特征，消除高海拔偏移下的方差相消与零方差除零异常。
- **气象断流三级兜底与畸变拒判 (`wx_outage_fallback`)**：实时桩号站 → 临近桩号站（含海拔气温直减率修正）→ 路段季节基线三级切换，结合温度缩放校准与自由能分布外检测拒判畸变传感器读数。
- **批不变性动态掩码打包 (`plow_batch_packer`)**：支持变长除雪路段批打包，保证 `batch=1` 与 `batch=N` 拼批推理特征误差 `< 1e-6`。
- **契约版本库与广播失效 (`plow_contract_vault`)**：基于 SQLite WAL `BEGIN IMMEDIATE` 乐观锁管理特征契约升降版，发布前执行算子 DAG 环检测，并按 `config_hash` 广播失效下游缓存。
- **凭证台账与离线核验 (`winter_feat_audit` / `plow_leak_probe`)**：维护防篡改 SHA-256 哈希链审计台账（`os.replace` 原子落盘），并提供未来穿越反事实检查、PSI 漂移与空切片安全评测。

## 快速运行

```bash
# 运行全量单元测试（零第三方依赖）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行标准演示与脏数据退化场景
PYTHONPATH=src python3 -m snowplow_route_feats.cli demo
PYTHONPATH=src python3 -m snowplow_route_feats.cli degraded

# 长短混批性能基准：对比原版全局填充与长度分桶，输出耗时/峰值内存比率（门限 0.8）
PYTHONPATH=src python3 -m snowplow_route_feats.cli bench
PYTHONPATH=src python3 -m snowplow_route_feats.cli bench --routes 600 --long-len 256 --strict

# 乱序分批 / 空槽补位 / 跨省道断流顺序不变性对抗回放（fuzz 与 fault-replay 等价）
PYTHONPATH=src python3 -m snowplow_route_feats.cli fuzz --cases 12
PYTHONPATH=src python3 -m snowplow_route_feats.cli fault-replay

# 系统同批放行策略规划；决策写入哈希链台账后可查询
PYTHONPATH=src python3 -m snowplow_route_feats.cli batch-plan --telemetry sample_data/plow_telemetry_dirty.json --record
PYTHONPATH=src python3 -m snowplow_route_feats.cli audit-query --event-type BATCH_CO_RELEASE_DECIDED

# 启动 HTTP 服务（默认 0.0.0.0:8000）
PYTHONPATH=src python3 -m snowplow_route_feats.cli serve --host 0.0.0.0 --port 8000
```

## 暴雪混批治理（本次验收要点）

- **长短轨迹分桶打包**（`plow_batch_packer.pack_length_buckets`）：按轨迹长度精确分桶（可叠加放行分组），短轨迹不再为整批最长轨迹填充；逐行掩码 Softmax/池化与原版 `pack_and_reduce` 数值一致（最大误差 `0.0`，契约 `< 1e-6`），结果按输入顺序返回。`plow_batch_packer.benchmark.run_mixed_length_benchmark` 与 `cli bench` 对比原版实现的耗时中位数与 `tracemalloc` 峰值内存，默认强混批场景比率约 **0.60 / 0.19**，门限 `time_ratio <= 0.8` 且 `memory_ratio <= 0.8`。
- **跨省道断流顺序不变**（`wx_outage_fallback`）：解析缓存键改为 `(contract_hash, corridor_id, segment_id, infer_epoch, 站点集内容指纹)`，消除跨省道相同 `segment_id` 碰撞与不同站点 feed 串缓存；查询/站点顺序置换、随机子批拆分、空槽补位下，断流路段结果与逐段（逐车）参考计算完全一致，由 `invariance_replay` 与 `cli fuzz/fault-replay` 持续核验。
- **契约并发回滚撤回隔离**（`plow_contract_vault` + `winter_feat_audit`）：回滚将被撤回版本标记 `WITHDRAWN` 并写 `contract_withdrawal_log`，回滚回执携带 `withdrawn_version`；管道以可重入锁串行化帧构建与发布/回滚，回滚后的新帧与新台账行只盖替换版本戳，撤回版本仅保留在不可篡改的历史载荷中。并发回滚经 SQLite `BEGIN IMMEDIATE` 乐观锁保证恰有一个赢家，其余返回 `STALE_CONTRACT_VERSION`（HTTP 409）。
- **同批放行由系统定且台账可查**（`batch_release_policy` + `configs/plow_feat_policy.json::co_batch_policy`）：按同走廊 / 同区域 / 兼容区域组 / 显式走廊对 / 跨走廊开关与长度比、批次容量做确定性（与输入顺序无关）贪心分组；每次帧构建与 `POST /api/batch/plan`（`record_decisions=true`）把 `BATCH_CO_RELEASE_DECIDED` 事件写入 SHA-256 哈希链台账，经 `GET /api/audit/batch-decisions`、`GET /api/audit/events`、`cli audit-query` 或 `audit-export` 均可查。

## 目录结构

- `src/snowplow_route_feats/`：顶层编排、SQLite WAL 连接管理、HTTP API 与 CLI 入口
- `src/snowplow_route_feats/<module>/`：8 个独立业务子包（各含 `__init__.py`、`contracts.py`、`service.py`）
- `configs/`：除雪特征策略配置与路段季节气象基线
- `sample_data/`：含时间穿越、传感器断流、空切片的样例数据集
- `docs/`：`DESIGN.md` 与 `SPEC.md`
- `tests/`：8 个模块单测与端到端集成测试

# 本地运行

当前项目为 Python 3.11 纯标准库工程（零第三方依赖），当前执行环境不提供 Docker，无需创建 `.venv`，也不要运行 `pip` / `uv install` 或 `docker compose`。

直接运行测试（0 秒启动）：

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

若当前环境已预装 `pytest`，也可直接运行：

```sh
PYTHONPATH=src python3 -m pytest -q
```

请优先使用仓库自带的 CLI 子命令进行终端探测、压测与对抗验证；启动服务时直接沿用 README 里的本地命令，去掉 `docker compose exec -T app`。

新增的验收探测命令（均为纯标准库、离线可跑）：

```sh
# 长短混批耗时/峰值内存对比原版，门限 0.8；JSON 输出含 time_ratio/memory_ratio/gate_passed
PYTHONPATH=src python3 -m snowplow_route_feats.cli bench
PYTHONPATH=src python3 -m snowplow_route_feats.cli bench --strict   # 门限不达标时退出码 2

# 乱序分批、站点顺序置换、随机子批、补空槽、跨省道断流与样例全链路回放
PYTHONPATH=src python3 -m snowplow_route_feats.cli fuzz --cases 12
PYTHONPATH=src python3 -m snowplow_route_feats.cli fault-replay --cases 12

# 系统同批放行规划；--record 会把 BATCH_CO_RELEASE_DECIDED 写入哈希链台账
PYTHONPATH=src python3 -m snowplow_route_feats.cli batch-plan --telemetry sample_data/plow_telemetry_dirty.json --record
PYTHONPATH=src python3 -m snowplow_route_feats.cli audit-query --event-type BATCH_CO_RELEASE_DECIDED
```

建议的验收顺序：全量测试（`Ran 78 tests ... OK`）→ `bench` 的 `gate_passed=true` 且两个比率 ≤ 0.8 → `fuzz`/`fault-replay` 的 `passed=true` 且 `max_*_abs_delta=0.0` → `demo`/`degraded` 退出码 0 且审计链 `chain_valid=true`。

# 六板回归输入自包含说明（S5 任务 B）

本目录是六板回归评测输入的唯一仓库内来源。`input_manifest.json` 登记每个输入的
sha256 / mtime / 来源；`benchmarks/input_manifest.py` 提供离线校验与 loader 友好的
`available` / `unavailable` 结果。

## 输入状态（离线盘点）

| 板卡 | 状态 | 文件 | sha256 | 来源 |
|---|---|---|---|---|
| M1 | available | `m1_taishan_palm_board.json` | `3c51832a…f4d9ffc67e` | `04-测试基准与实例工程_benchmarks/评测原始数据/m1_taishan_palm_board.json`（逐字节复制） |
| M2 | available | `m2_cyberduck_board.json` | `8cf4d36e…d5c04b3142389d1084` | `评测原始数据/m2_cyberduck_board.json`（逐字节复制） |
| M3 | available | `m3_rk3566_nas_board.json` | `91f3cdd9…b02b4e52796ae41b59efe877c0c7b61` | 仓库内既有副本，与 `评测原始数据/m3_rk3566_nas_board.json` 同 sha256，未重复复制 |
| M4 | available | `m4_taishan_rk3566_board.json` | `2509d037…a235a2f8c971072b153ec44e35d4a14a14c3` | 仓库内既有副本，与 `评测原始数据/m4_taishan_rk3566_board.json` 同 sha256，未重复复制 |
| hs_huangshan_4L | unavailable | `hs_huangshan_4L_board.json`（待重采） | — | 旧 dump `D:\功放\.tmp\hs-pcb-dump.json` 缺 `copper` 段，禁止参与对外报告 |
| mb1_6L | unavailable | `mb1_6L_board.json`（待落盘） | — | `D:\功放\eda-work\SAC1-v9\router\board.json`（本机 D: 不存在） |

完整文件名/hash/mtime 以 `input_manifest.json` 为准。M1/M2 的 `orig_drc` 也同步复制到本目录。

## 离线校验命令

```bash
cd /e/gpurouter
export TEMP='E:\gpurouter\.tmp' TMP='E:\gpurouter\.tmp' CUPY_CACHE_DIR='E:\gpurouter\.cupy-cache'
.venv/Scripts/python.exe -m benchmarks.input_manifest          # 4/6 ready
.venv/Scripts/python.exe -m benchmarks.input_manifest --board hs --json
.venv/Scripts/python.exe benchmarks/run_mature_vs_manual.py --check-inputs
```

`--check-inputs` 不跑 EDA、不跑布线；对 hs/mb1 明确输出 `unavailable`、原因与重采命令。
`benchmarks.run_mature_vs_manual.run_one` 对缺失输入直接返回 `status="unavailable"`，
不再从旧 D: 路径回退，也不会产生任何伪指标进入报告。

## 真机前置条件（本任务不启动）

1. **hs 重采**：在公司真机 EDA daemon + 黄山派工作副本上执行
   `easyeda pcb dump --include-copper --out benchmarks/data/hs_huangshan_4L_board.json --project <黄山派工作副本>`，
   校验 JSON 含 `copper` 段、`copper.lines`/`copper.vias` 非空、`pour_nets` 非空、`manual_via > 0`。
2. **mb1 落盘**：从 `D:\功放\eda-work\SAC1-v9\router\board.json` 复制到
   `benchmarks/data/mb1_6L_board.json`，登记 sha256/mtime/来源，更新 manifest 状态为 available。
3. **原生 DRC 刷新**：六板 SES 齐备后，按 `scripts/refresh_native_drc.py` 的固定顺序采集并落盘
   `{tag}_native_drc.json`（带 `ses_sha256/ses_mtime/drc_mtime` 与 `drc_mtime >= ses_mtime` 断言）。
4. **六板全量回归**：以上齐备 + GPU 预算 + 冻结源码后再跑 `run_mature_vs_manual.py`，先另存 canonical 报告副本。

本任务未改三道裁判锁、未改 `GPUROUTER_BATCH_ROUTE` 默认值、未改算法、未跑长评测、未 commit/PR。

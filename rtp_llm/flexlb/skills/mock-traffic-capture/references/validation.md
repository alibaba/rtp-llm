# 离线验收与容量测量

使用 `--keep-shards` 留下的连续段。每段目录须包含 `shards/frontend/<Pod>/worker-<序号>-*.jsonl.gz` 及按需提供的 `shards/vit/<Pod>/vit-*.jsonl.gz`。计划示例中的 `shards` 相对计划文件路径解析。

```json
{
  "frontend_workers": { "frontend-pod-address": 4 },
  "vit_pods": 1,
  "sort_mib": 64,
  "max_missing_rate": 0.01,
  "segments": [
    {
      "start_ms": 1794275460000,
      "end_ms": 1794275580000,
      "shards": "1794275460000/shards"
    }
  ]
}
```

```bash
offline=rtp_llm/flexlb/mock-framework/scripts/traffic-capture/offline.py
uv run --no-project --with zstandard==0.25.0 "$offline" compare "$plan" "$new_output_dir"
```

`comparison.json` 包含全量 SQLite 与分桶归并的逐段 `ingest_seconds`、`work_peak_allocated_bytes` 和 `routing_reuse_loss_pp`，同时给出封装耗时、成品体积、请求数、图片数和 SHA-256。工作盘峰值统计各自的输出目录，Linux 上包含进程仍打开的匿名临时文件。输入归档和外部下载暂存不计入这一列。

全量复用验收要求两组请求数、媒体引用数及两种粒度的重复 token 数一致。再用相同 Case 读取成品，核对输出量语义、多模态展开及对应请求的路径。理论复用率的分母是全部入库请求的展开 token 数。引擎真实命中率还由容量、路由和请求时序决定。

长批次按计划容量逐档扩充历史，给每档保留相同的末段探针。记录探针提交时间、归并时间、待处理段、磁盘最低余量和收尾时间。上线前在实际峰值请求速率下检查积压能否消退。段归并跟不上时，先调工作盘、缓冲或批次容量，并复跑同输入验收。归档精度保持全量前缀匹配。

## 离线流量分析与图表导出

在 `rtp_llm/flexlb/mock-framework/scripts/traffic-capture` 下运行。需要 Python 3、NumPy、zstandard、Matplotlib 和 PATH 中支持单文件源码执行的 JDK 11+。使用有足够临时空间的本地输出目录；工具逐个处理输入，本次 560 万请求的量级建议预留 2 GiB 以上临时磁盘及数 GiB 内存。

```bash
python3 analyze.py glm.mckidx deepseek.mckidx --output traffic-report
```

输入可以是一份或多份，文件名用作图例。输出目录使用新名称。打开 `index.html` 可离线查看，`traffic.pdf` 和三份 PNG 可直接分享，`metrics.json` 保存数据。加 `--text-only` 可只对纯文本请求重新计算。默认比较匿名文本链，独立媒体表不参与前缀匹配。时长按最后到达毫秒所在的整秒结束估算，文件不含窗口结束后的静默时长。

- 总量突增比较滑动 10 秒与前 60 秒，热点按对齐的完整 10 秒窗选同一深度下绝对 QPS 增量最大的前缀。图中每条热点线始终跟踪固定前缀。
- 两种历史分布均按到达顺序比较，以 512-token 完整块计量，分别按比例和长度分箱。同毫秒请求保留文件顺序。间隔统计区分最近达到门槛的请求和最近包含最长匹配前缀的请求。
- 树数按真实分叉点、请求在内部分支终止的位置和重复终点分箱。零共享请求各计一棵。每棵树的大小取全部后代请求数，父子覆盖允许重叠。无观测分位数以 JSON null 表示。

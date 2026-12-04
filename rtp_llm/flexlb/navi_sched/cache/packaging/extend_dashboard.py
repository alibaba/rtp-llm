"""Extend NaviSched cache views and standardize shared dashboard selectors."""

import argparse
import copy
import json
import re
from pathlib import Path


def extend_dashboard(original):
    dashboard = copy.deepcopy(original)
    if dashboard.get('uid') != 'navi-sched-online':
        raise ValueError('expected the NaviSched dashboard')
    panels = dashboard.setdefault('panels', [])
    if any(panel.get('description') == 'navi_sched_cache' for panel in panels):
        raise ValueError('cache sections already exist; inspect before updating')
    def walk(values):
        for panel in values:
            yield panel
            yield from walk(panel.get('panels', []))
    panel_id = max((panel['id'] for panel in walk(panels)), default=0)
    y = max((p.get('gridPos', {}).get('y', 0) + p.get('gridPos', {}).get('h', 1)
             for p in panels), default=0)
    for role, title in [('cache_server', '缓存服务端'), ('cache_client', '缓存客户端')]:
        panel_id += 1
        row = {'id': panel_id, 'title': title, 'description': 'navi_sched_cache',
               'type': 'row', 'collapsed': True, 'gridPos': {'x': 0, 'y': y, 'w': 24, 'h': 1}, 'panels': []}
        specs = [
            ('操作 QPS', [('operation_qps', 'QPS')], 'ops', 'sum'),
            ('传输吞吐', [('payload_bytes_per_second', '有效载荷')], 'Bps', 'sum'),
            ('非成功操作 QPS', [('failure_qps', '非成功操作')], 'ops', 'sum'),
            ('执行延迟' if role == 'cache_server' else 'RPC 批次完成延迟',
             [('operation_latency_ms', '延迟')], 'ms', 'global_avg'),
        ]
        if role == 'cache_server':
            specs.insert(0, ('缓存容量', [('budget_bytes', '可用预算'), ('remaining_bytes', '剩余容量')], 'bytes', 'sum'))
        for index, (name, metrics, unit, aggregator) in enumerate(specs):
            panel_id += 1
            targets = []
            for offset, (metric, alias) in enumerate(metrics):
                tags = {'role': role}
                operation_metric = metric not in ('budget_bytes', 'remaining_bytes')
                if operation_metric:
                    tags.update(operation='*', status='*')
                targets.append({'metric': 'navi_sched.cache.'+metric, 'alias': alias+
                    (' / operation=$tag_operation / status=$tag_status' if operation_metric else ''),
                    'refId': chr(65+offset), 'tenant': 'default', 'tags': tags,
                    'aggregator': aggregator, 'downsampleAggregator': 'avg',
                    'downsampleFillPolicy': 'none', 'granularity': 'auto',
                    'aggregateMethod': 'highest average', 'aggregateNumber': 100,
                    'isFirst': offset == 0, 'hide': False, 'groupBy': ''})
            row['panels'].append({'id': panel_id, 'title': name, 'type': 'graph', 'datasource': None,
                'gridPos': {'x': index % 2 * 12, 'y': y+1+index//2*8, 'w': 12, 'h': 8},
                'lines': True, 'linewidth': 1, 'legend': {'show': True},
                'yaxes': [{'format': unit, 'show': True}, {'format': 'short', 'show': True}],
                'targets': targets})
        panels.append(row)
        y += 1 + (len(specs)+1)//2 * 8
    return configure_cache_filters(dashboard)


def describe_storage_accounting(panel, role):
    """Clarify existing byte counters without changing targets or selectors."""
    metrics = {target.get("metric", "").removeprefix("navi_sched.cache.")
               for target in panel.get("targets", [])}
    description = None
    if role == "cache_server" and metrics & {
            "budget_bytes", "remaining_bytes", "used_bytes", "utilization_pct"}:
        description = (
            "服务端容量口径：budget 是配置的 LRU 缓存预算；used 是 autil Cache GetUsage 的 charge，"
            "remaining=max(预算-charge,0)，利用率按同一口径计算。charge 包含已提交 payload、"
            "目录/删除标记等元数据及估计开销、尚未提交的 quota reservation；不是 RSS、"
            "容器空闲内存或纯 Tensor 大小，也不提供独立 quota 字节分项。"
            "客户端本地未删除 Key 字节与共享服务端 charge 不能直接对账：还存在多副本、"
            "其他客户端、元数据和 quota。内存须按同 Host、同时间 bucket 比较。")
    elif role == "cache_server" and "reclaimed_bytes_per_second" in metrics:
        description = (
            "服务端回收字节口径：deleter 按实际释放 Entry.bytes.size() 上报，包含相应记录的"
            "序列化数据字节，不包含该记录全部 LRU charge 或分配器开销；quota reservation 的"
            "bytes 为空，回收字节为 0，即使释放了非零 charge。回收吞吐不是完整释放容量，"
            "不能用它与 used 的变化闭合库存，也不能据此计算 RSS 下降。")
    elif role == "cache_client" and "client_written_bytes" in metrics:
        description = (
            "客户端本地待删字节口径：仅该 SDK 实例观察并确认的、尚未由本实例删除的 Key 前缀，"
            "不含副本。远端淘汰或其他实例删除不会反向更新此计数；共享服务端 charge 还包含"
            "其他客户端、多副本、元数据估计开销及 quota reservation，不能与本图直接相减或闭合库存。")
    if description:
        before = panel.get("description", "")
        if description not in before:
            panel["description"] = before + ("\n" if before else "") + description


def configure_cache_observability(original):
    """Add physical chunk and complete client API views to existing cache rows."""
    dashboard = copy.deepcopy(original)
    def walk(panels):
        for panel in panels:
            yield panel
            yield from walk(panel.get("panels", []))
    panel_id = max(p.get("id", 0) for p in walk(dashboard["panels"]))
    specs = {
        "缓存服务端": [
            ("缓存利用率", "utilization_pct", "percent", "global_avg", {}),
            ("已用缓存", "used_bytes", "bytes", "sum", {}),
            ("Chunk 写入 QPS", "operation_qps", "ops", "sum", {"operation": "0", "status": "0"}),
            ("Chunk 读取 QPS", "operation_qps", "ops", "sum", {"operation": "2", "status": "0"}),
            ("Chunk 写入吞吐", "payload_bytes_per_second", "Bps", "sum", {"operation": "0", "status": "0"}),
            ("Chunk 读取吞吐", "payload_bytes_per_second", "Bps", "sum", {"operation": "2", "status": "0"}),
            ("Chunk 写入服务端处理延迟", "operation_latency_ms", "ms", "global_avg", {"operation": "0", "status": "0"}),
            ("Chunk 读取服务端处理延迟", "operation_latency_ms", "ms", "global_avg", {"operation": "2", "status": "0"}),
            ("Chunk 大小", "chunk_write_bytes", "bytes", "global_avg", {"operation": "0", "status": "0"}),
            ("Chunk 写入失败 QPS", "failure_qps", "ops", "sum", {"operation": "0", "status": "*"}),
            ("Chunk 读取未命中 QPS", "operation_qps", "ops", "sum", {"operation": "2", "status": "1"}),
            ("删除 Key 请求 QPS", "operation_qps", "ops", "sum", {"operation": "3"}),
            ("删除 Key 服务端处理延迟", "operation_latency_ms", "ms", "global_avg", {"operation": "3"}),
            ("回收记录 QPS", "reclaim_qps", "ops", "sum", {"reason": "delete", "record_type": "*"}),
            ("淘汰记录 QPS", "reclaim_qps", "ops", "sum", {"reason": "eviction", "record_type": "*"}),
            ("回收字节吞吐", "reclaimed_bytes_per_second", "Bps", "sum", {"reason": "delete", "record_type": "*"}),
            ("淘汰字节吞吐", "reclaimed_bytes_per_second", "Bps", "sum", {"reason": "eviction", "record_type": "*"}),
            ("会话结束 Quota 回收 QPS", "reclaim_qps", "ops", "sum", {"reason": "session_failed", "record_type": "*"})],
        "缓存客户端": [
            ("写入端到端延迟", "client_operation_latency_ms", "ms", "global_avg", {"operation": "0", "status": "0"}),
            ("拉取端到端延迟", "client_operation_latency_ms", "ms", "global_avg", {"operation": "2", "status": "0"}),
            ("写入 QPS", "client_operation_qps", "ops", "sum", {"operation": "0", "status": "0"}),
            ("读取成功 QPS", "client_read_success_qps", "ops", "sum", {}),
            ("读取成功 Chunk 数", "client_read_success_chunks", "short", "global_avg", {}),
            ("读取成功 Key 总大小", "client_read_success_bytes", "bytes", "global_avg", {}),
            ("读取未命中 QPS", "client_operation_qps", "ops", "sum", {"operation": "2", "status": "1"}),
            ("写入失败 QPS", "client_operation_qps", "ops", "sum", {"operation": "0", "status": "100"}),
            ("读取失败 QPS", "client_operation_qps", "ops", "sum", {"operation": "2", "status": "100"}),
            ("新增写入 Key QPS", "client_new_key_qps", "ops", "sum", {}),
            ("本客户端未删除 Key 数", "client_written_keys", "short", "sum", {}),
            ("本客户端未删除 Key 总大小", "client_written_bytes", "bytes", "sum", {}),
            ("写入 Key 累计大小", "client_written_key_bytes", "bytes", "global_avg", {}),
            ("单次追加大小", "client_operation_bytes", "bytes", "global_avg", {"operation": "0", "status": "0"}),
            ("有效写入吞吐", "client_payload_bytes_per_second", "Bps", "sum", {"operation": "0", "status": "0"}),
            ("有效读取吞吐", "client_payload_bytes_per_second", "Bps", "sum", {"operation": "2", "status": "0"}),
            ("内部索引读取 QPS", "client_operation_qps", "ops", "sum", {"operation": "16", "status": "*"}),
            ("内部索引读取吞吐", "client_payload_bytes_per_second", "Bps", "sum", {"operation": "16", "status": "0"}),
            ("内部索引读取端到端延迟", "client_operation_latency_ms", "ms", "global_avg", {"operation": "16", "status": "*"}),
            ("旧版整 Key 回退读取 QPS", "client_operation_qps", "ops", "sum", {"operation": "17", "status": "*"}),
            ("旧版整 Key 回退读取吞吐", "client_payload_bytes_per_second", "Bps", "sum", {"operation": "17", "status": "0"}),
            ("旧版整 Key 回退读取端到端延迟", "client_operation_latency_ms", "ms", "global_avg", {"operation": "17", "status": "*"}),
            ("Chunk 写入 QPS", "operation_qps", "ops", "sum", {"operation": "0", "status": "0"}),
            ("Chunk 读取 QPS", "operation_qps", "ops", "sum", {"operation": "2", "status": "0"}),
            ("Chunk 写入 RPC 批次延迟", "operation_latency_ms", "ms", "global_avg", {"operation": "0", "status": "0"}),
            ("Chunk 读取 RPC 批次延迟", "operation_latency_ms", "ms", "global_avg", {"operation": "2", "status": "0"}),
            ("回收 Key 请求 QPS", "client_operation_qps", "ops", "sum", {"operation": "3"}),
            ("回收 Key 端到端延迟", "client_operation_latency_ms", "ms", "global_avg", {"operation": "3"})]
            + [(title, "call_failure_qps", "ops", "sum",
                {"operation": operation, "status": "100", "failure_reason": "*", "navi_ec": "*"})
               for title, operation in [("Chunk 写入无回复原因 QPS", "0"),
                                        ("元数据查询无回复原因 QPS", "1"),
                                        ("Chunk 读取无回复原因 QPS", "2"),
                                        ("Key 回收无回复原因 QPS", "3"),
                                        ("Quota 申请无回复原因 QPS", "4"),
                                        ("容量查询无回复原因 QPS", "5")]]}
    y = None
    for row in dashboard["panels"]:
        if row.get("description") != "navi_sched_cache":
            continue
        if y is None:
            y = row["gridPos"]["y"]
        row["gridPos"]["y"] = y
        panels = row["panels"]
        # The legacy reason also covers normal session closure, not only failures.
        for panel in panels:
            if panel["title"] == "失败会话 Quota 回收 QPS":
                panel["title"] = "会话结束 Quota 回收 QPS"
        template = copy.deepcopy(panels[0])
        obsolete = {"操作 QPS", "传输吞吐", "非成功操作 QPS", "执行延迟", "RPC 批次完成延迟",
                    "Chunk 写入执行延迟", "回收和淘汰字节吞吐", "写入调用 QPS"}
        panels[:] = [p for p in panels if p["title"] not in obsolete]
        titles = {p["title"] for p in panels}
        for title, metric, unit, aggregator, tags in specs[row["title"]]:
            existing = next((p for p in panels if p["title"] == title), None)
            panel_id += 1
            panel = copy.deepcopy(template)
            panel.update(id=existing["id"] if existing else panel_id, title=title, fill=0, decimals=2)
            panel["yaxes"][0]["format"] = unit
            target = copy.deepcopy(template["targets"][0])
            target.update(metric="navi_sched.cache." + metric, aggregator=aggregator, alias=title,
                          refId="A", tags=dict(role="cache_server" if row["title"] == "缓存服务端" else "cache_client", **tags))
            target["cache_fixed_tags"] = tags
            panel["targets"] = [target]
            panel["description"] = "navi_sched_cache_operation_detail"
            if tags.get("reason") == "session_failed":
                panel["description"] += (
                    "\n历史 reason=session_failed 同时包含正常和异常会话结束时释放的未提交预约。"
                    "该指标不能单独证明客户端崩溃或请求失败；Quota 没有 payload 字节。")
            if tags.get("operation") in ("16", "17"):
                panel["description"] += (
                    "\nSPI 内部索引读取" if tags["operation"] == "16" else "\nSPI 旧版整 Key 回退读取")
                panel["description"] += (
                    "，独立于对外 GET(operation2)和读取成功计数。status0 为返回非空/空字节对象，"
                    "status1 为 None 未命中，status100 为异常；同一父调用的多次内部读取分别计数。"
                    "字节是该次内部 _get 返回的已校验前缀流，包含记录 framing；不是物理 GET 总字节或业务 Tensor 净大小。"
                    "延迟覆盖 _get 的发现/元数据/分块请求、校验与重组，不含后续 SPI 记录解析，也不是纯网络延迟。"
                    "App、Deployment 和唯一 Host 复用原有变量；空闲 QPS/吞吐由客户端 seed0，未发生操作不造延迟样本。")
            if metric == "call_failure_qps":
                panel["description"] += (
                    "\n客户端单 RPC 槽位无回复次数，按 failure_reason 和 Navi ec 分组；不是最终业务失败。"
                    "deadline 表示本地截止时间前未收到 dispatch；stream_closed 表示会话完成的空回调；"
                    "unknown 表示未分类。navi_ec=0 也可能是正常 EOF，不能仅凭此认定网络或远端故障。"
                    "包含内部元数据查询、重试及副本切换；目录查询归入元数据查询，文件删除归入 Key 回收。"
                    "只产生失败事件，没有事件时允许无数据，不填零。")
            if existing:
                panels[panels.index(existing)] = panel
            else:
                panels.append(panel)
        # SUMMARY exports distinct scalar metrics. Never ask Druid to compute
        # request percentiles from the existing per-snapshot Gauge averages.
        role = "cache_server" if row["title"] == "缓存服务端" else "cache_client"
        family = ("operation_latency_distribution_ms" if row["title"] == "缓存服务端"
                  else "client_operation_latency_distribution_ms")
        operations = ([("Chunk 写入请求执行", "0"), ("Chunk 读取请求执行", "2"),
                       ("Key 回收请求执行", "3")] if row["title"] == "缓存服务端" else
                      [("写入端到端延迟", "0"), ("拉取端到端延迟", "2"),
                       ("回收 Key 端到端延迟", "3")])
        for name, operation in operations:
            title = name + " / 实例 P95/P99 最大值"
            existing = next((p for p in panels if p["title"] == title), None)
            panel_id += 1
            panel = copy.deepcopy(template)
            measurement = ("服务端单次 RPC 请求执行阶段耗时，不包含序列化和网络传输。"
                           if role == "cache_server" else
                           {"0": "SDK append/append_file 单次调用端到端耗时；SPI put_tensors 可能包含多次 append。",
                            "2": "SDK get/get_file 单次调用端到端耗时。",
                            "3": "SDK delete/delete_files 单次调用端到端耗时。"}[operation]
                           + "计时范围为 client._report_operation，不是整次视频或整 Key 所有文件的总耗时，也不是纯网络延迟。")
            panel.update(id=existing["id"] if existing else panel_id, title=title,
                         fill=0, decimals=2, description="navi_sched_cache_instance_percentile\n"
                         + measurement
                         + "少于 100 个样本时使用精确样本分位数；至少 100 个样本时使用 DDSketch，约 1% 相对精度。"
                         "SDK 实例采样窗口内请求的 P95/P99；跨所选 Host 实例及绘图下采样窗口取最大值。"
                         "不是合并请求后的全局分位数，不平均 P95/P99；没有请求时不填零。"
                         + ("Key 回收包含所有请求状态；一次请求可回收多个 Chunk，不表示被动淘汰耗时。"
                            if operation == "3" else "仅包含成功请求。"))
            panel["yaxes"][0]["format"] = "ms"
            panel["legend"] = dict(show=True, max=True, avg=False, min=False, current=False)
            tags = {"operation": operation, **({"status": "0"} if operation != "3" else {})}
            panel["targets"] = []
            for index, percentile in enumerate(("p95", "p99")):
                target = copy.deepcopy(template["targets"][0])
                target.update(metric="navi_sched.cache." + family + "." + percentile,
                              aggregator="max", downsampleAggregator="max",
                              downsampleFillPolicy="none", refId=chr(65 + index),
                              alias=percentile.upper(), cache_percentile_label=percentile.upper(),
                              cache_instance_percentile=True, cache_fixed_tags=tags,
                              tags=dict(role=role, **tags), isFirst=index == 0, hide=False)
                panel["targets"].append(target)
            if existing:
                panels[panels.index(existing)] = panel
            else:
                panels.append(panel)
        host_table = next((p for p in panels if p.get("description") == "navi_sched_cache_host_list"), None)
        if host_table is None:
            panel_id += 1
            host_table = {"id": panel_id, "description": "navi_sched_cache_host_list"}
            panels.append(host_table)
        # The shared selector returns at most 100 suggestions. A grouped STATUS
        # query can enumerate the actual hosts and link to the same variable.
        role = "cache_server" if row["title"] == "缓存服务端" else "cache_client"
        selection = ["${" + v["name"] + ":queryparam}" for v in dashboard["templating"]["list"]
                     if v["name"] not in ("host", "client_host") and not v["name"].startswith(("cache_client_", "cache_server_"))]
        link = ("/d/navi-sched-online/navisched-xian-shang-diao-du-yu-yu-ce-jing-du"
                "?from=${__from}&to=${__to}&" + "&".join(selection) + "&var-host=${__cell:raw}")
        host_table.update(
            type="table-old", title="活跃主机", datasource=template.get("datasource"),
            timeFrom="5m", hideTimeOverride=True, transform="timeseries_aggregations",
            columns=[{"text": "Current", "value": "current"}], showHeader=True, pageSize=25,
            styles=[{"pattern": "Metric", "alias": "Host", "type": "string", "filterable": True,
                     "link": True, "linkUrl": link, "linkTargetBlank": False},
                    {"pattern": "Current", "type": "hidden"}],
            targets=[{"metric": "navi_sched.role.alive", "alias": "$tag_host_ip", "refId": "A",
                      "tenant": "default", "tags": {"role": role}, "aggregator": "max",
                      "downsampleAggregator": "max", "downsampleFillPolicy": "none",
                      "granularity": "1m", "aggregateMethod": "highest average", "aggregateNumber": 2000,
                      "cache_fixed_tags": {}}])
        for panel in panels:
            describe_storage_accounting(panel, role)
        for index, panel in enumerate(panels):
            panel["gridPos"] = dict(x=index % 2 * 12, y=row["gridPos"]["y"] + 1 + index // 2 * 8, w=12, h=8)
        y += 1 + (len(panels) + 1) // 2 * 8
    return dashboard


def unify_host_selector(original):
    """Use the existing Host selector throughout the entire dashboard."""
    def replace(value):
        if isinstance(value, str):
            for old in ("client_host", "master_pod_ip", "host_ip"):
                value = value.replace("&${" + old + ":queryparam}", "")
                value = value.replace("[[" + old + "]]", "[[host]]")
                value = value.replace("${" + old + ":regex}", "${host:regex}")
                value = value.replace("${" + old + "}", "${host}")
                value = re.sub(r"\$" + old + r"\b", "$host", value)
            return value
        if isinstance(value, list):
            return [replace(v) for v in value]
        if isinstance(value, dict):
            return {key: replace(v) for key, v in value.items()}
        return value
    dashboard = replace(original)
    variables = dashboard.setdefault("templating", {}).setdefault("list", [])
    variables[:] = [v for v in variables if v["name"] not in ("client_host", "master_pod_ip", "host_ip")]
    return dashboard


def configure_shared_deployment_queries(original):
    """Enumerate shared deployments within selected Apps, including cache roles.

    The datasource suggest DSL treats a pipe-separated role as one literal.
    An App-bounded query without role keeps original master/client identities
    and cache_server/cache_client identities discoverable. Panel role filters
    still select the correct component.
    """
    dashboard = copy.deepcopy(original)
    for variable in dashboard.get("templating", {}).get("list", []):
        if variable.get("name") in ("master_deployment", "client_deployment"):
            query = "suggest_tagv(navi_sched.role.alive,deployment_name,hippo_app=[[app]])(1h-ago)(default)"
            variable["query"] = query
            variable["definition"] = query
    return dashboard


def configure_cache_filters(original):
    """Bind cache panels to existing NaviSched selectors without adding variables."""
    dashboard = configure_shared_deployment_queries(configure_cache_observability(unify_host_selector(original)))
    if dashboard.get("uid") != "navi-sched-online":
        raise ValueError("expected the NaviSched dashboard")
    variables = dashboard.setdefault("templating", {}).setdefault("list", [])
    variables[:] = [v for v in variables if not v["name"].startswith(("cache_server_", "cache_client_"))]
    shared = {v["name"]: v for v in variables}
    required = {"app", "master_deployment", "client_deployment", "host",
                "master_pod_role"}
    if required - shared.keys():
        raise ValueError("missing shared NaviSched selectors: " + ", ".join(sorted(required - shared.keys())))
    # All components report the same role.alive identity metric. Keep the
    # existing variable names and selections; include cache roles in the index.
    for name, tag, scopes in [
            ("host", "host_ip", "hippo_app=[[app]]")]:
        query = "suggest_tagv(navi_sched.role.alive," + tag + "," + scopes + ")(5m-ago)(default)"
        shared[name]["query"] = query
        shared[name]["definition"] = query
    shared["app"]["multi"] = True
    current = shared["app"].get("current", {})
    for field in ("value", "text"):
        if field in current and not isinstance(current[field], list):
            current[field] = [current[field]]
    shared["master_pod_role"]["allValue"] = "*"
    shared["master_deployment"]["label"] = "服务端 Deployment"
    shared["master_pod_role"]["label"] = "容器角色"
    def configure(panels):
        for panel in panels:
            for target in panel.get("targets", []):
                host_list = panel.get("description") == "navi_sched_cache_host_list"
                if not host_list and not target.get("metric", "").startswith("navi_sched.cache."):
                    continue
                role = target.get("tags", {}).get("role")
                if role not in ("cache_server", "cache_client"):
                    continue
                tags = {"role": role, "hippo_app": "[[app]]",
                        "deployment_name": "[[master_deployment]]" if role == "cache_server" else "[[client_deployment]]",
                        "host_ip": "[[host]]",
                        "hippo_role": "[[master_pod_role]]", "container_ip": "[[host]]"}
                fixed = target.get("cache_fixed_tags")
                if fixed is not None:
                    tags.update(fixed)
                elif target["metric"] not in ("navi_sched.cache.budget_bytes", "navi_sched.cache.remaining_bytes"):
                    tags.update(operation="*", status="*")
                target["tags"] = tags
                target["downsampleInterval"] = "20s"
                prefix = target.get("alias", "").split(" / ")[0]
                # OpenTSDB tags implicitly group by every wildcard. Use filters
                # to aggregate selected nodes and keep only intentional dimensions.
                grouped = {"host_ip"} if host_list else {"operation", "status", "reason", "record_type", "failure_reason", "navi_ec"}
                target["filters"] = [dict(tagk=name, type="wildcard" if value == "*" else "literal_or",
                                          filter=value, groupBy=name in grouped)
                                     for name, value in sorted(tags.items())]
                if host_list:
                    # KMon drops the shared "None" All value. Keep a grouping
                    # wildcard first so an explicit selection can override it.
                    target["filters"].insert(0, dict(tagk="host_ip", type="wildcard", filter="*", groupBy=True))
                target["alias"] = prefix
                if tags.get("status") == "*":
                    target["alias"] += " / status=$tag_status"
                if tags.get("record_type") == "*":
                    target["alias"] += " / $tag_record_type"
            configure(panel.get("panels", []))
    configure(dashboard.get("panels", []))
    return standardize_dashboard(dashboard)



def repair_cache_query_grouping(original):
    """Repair cache labels/grouping without rewriting other dashboard content.

    A cache App grouping anchor survives the legacy All=None substitution. The
    following optional app filter still narrows it for concrete selections.
    """
    dashboard = copy.deepcopy(original)
    def walk(panels, resource_overview=False):
        for panel in panels:
            overview = resource_overview or panel.get("title") == "Master - 容器资源与健康"
            if panel.get("type") == "row" and any(word in panel.get("title", "") for word in ("单机", "详情", "明细")):
                overview = False
            yield panel, overview
            yield from walk(panel.get("panels", []), overview)
    for panel, resource_overview in walk(dashboard.get("panels", [])):
        for target in panel.get("targets", []):
            if resource_overview:
                for item in target.get("filters", []):
                    if item.get("tagk") in ("host_ip", "host", "ip", "container_ip", "physical_host_ip"):
                        item["groupBy"] = False
                target["alias"] = " / ".join(part for part in target.get("alias", panel.get("title", "")).split(" / ")
                                             if not any("$tag_" + tag in part for tag in ("host_ip", "host", "ip", "container_ip", "physical_host_ip")))
            if not target.get("metric", "").startswith("navi_sched.cache."):
                continue
            filters = target.get("filters", [])
            if not any(item.get("tagk") == "hippo_app" and item.get("filter") == "*"
                       and item.get("groupBy") for item in filters):
                filters.insert(0, dict(tagk="hippo_app", type="wildcard", filter="*", groupBy=True))
            target["filters"] = filters
            # Cache overview curves aggregate selected Hosts, matching the
            # scheduler's aggregate views. The existing Host filter stays exact;
            # only the active-host detail table deliberately expands addresses.
            for item in filters:
                if item.get("tagk") == "hippo_app":
                    item["groupBy"] = True
                if item.get("tagk") in ("deployment_name", "hippo_role", "host_ip", "host", "ip", "container_ip", "physical_host_ip"):
                    item["groupBy"] = False
            summary = target.get("cache_instance_percentile", False)
            if summary:
                for item in filters:
                    if item.get("tagk") in ("host_ip", "container_ip", "physical_host_ip"):
                        item["groupBy"] = False
            # Optional All=None dimensions are deliberately not forced back into
            # grouping; their selectors keep working when chosen explicitly.
            alias = " / ".join(part for part in target.get("alias", panel["title"]).split(" / ")
                               if not any("$tag_" + name in part for name in
                                          ("deployment_name", "hippo_role", "host_ip", "host", "ip", "container_ip", "physical_host_ip")))
            if summary:
                alias = target["cache_percentile_label"] + " / 所选 Host 最大值"
            if "$tag_hippo_app" not in alias:
                alias += " / $tag_hippo_app"
            target["alias"] = alias
        if resource_overview and panel.get("targets"):
            description = "容器资源与网络汇总所选 Host，不逐 IP 绘制；Host 筛选和应用/角色分组仍生效。各 target 原有 sum/avg/max 及时间下采样保持不变；max 表示所选节点的最大值，不代表集群总量。"
            if description not in panel.get("description", ""):
                panel["description"] = panel.get("description", "") + "\n" + description
        if any(target.get("metric", "").startswith("navi_sched.cache.") for target in panel.get("targets", [])):
            description = "主图按应用及有意义的状态/原因汇总所选 Host，Host 筛选仍限定查询范围，默认不按 IP 分曲线。QPS、字节和计数沿用 sum；普通耗时/大小沿用 global_avg 的 SDK 样本均值口径；实例 P95/P99 沿用 max，不是全局请求分位数。"
            if any(target.get("metric") == "navi_sched.cache.utilization_pct" for target in panel.get("targets", [])):
                description += "缓存利用率是所选 Host 节点利用率的算术平均；预算不同时不等于总 used/总 budget 的加权利用率。"
            if description not in panel.get("description", ""):
                panel["description"] = panel.get("description", "") + "\n" + description
    return dashboard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    document = json.loads(args.input.read_text())
    original = document.get('dashboard', document)
    dashboard = (configure_cache_filters(original) if any(
        p.get("description") == "navi_sched_cache" for p in original.get("panels", []))
        else extend_dashboard(original))
    dashboard = standardize_dashboard(dashboard)
    args.output.write_text(json.dumps(dashboard, ensure_ascii=False, indent=2))


def standardize_dashboard(original):
    """Bind one Host across business and container panels with supported KMon filters."""
    dashboard = configure_shared_deployment_queries(unify_host_selector(original))
    for variable in dashboard.get("templating", {}).get("list", []):
        if variable["name"] == "host":
            variable["allValue"] = ".*"
            current = variable.get("current", {})
            values = current.get("value", [])
            values = values if isinstance(values, list) else [values]
            if any(value in ("*", "None", "$__all", "All") for value in values):
                current["value"] = ["$__all"] if variable.get("multi") else "$__all"
                current["text"] = ["All"] if variable.get("multi") else "All"
            variable["description"] = "All 表示通配 *，支持单选和多选。旧链接中的裸 * 参数应删除或改为 All。"
        for field in ("query", "definition"):
            if isinstance(variable.get(field), str):
                variable[field] = variable[field].replace(",host_ip=[[host]]", "").replace(",host_ip=regexp(^${host:regex}$)", "")

    def walk(panels):
        for panel in panels:
            yield panel
            yield from walk(panel.get("panels", []))

    next_id = max((panel.get("id", 0) for panel in walk(dashboard["panels"])), default=0)

    def split_ambiguous_queries(panels):
        nonlocal next_id
        result = []
        for panel in panels:
            if panel.get("panels"):
                children = panel["panels"]
                panel["panels"] = split_ambiguous_queries(children)
                if len(children) != len(panel["panels"]):
                    x, y, height = 0, panel.get("gridPos", {}).get("y", 0) + 1, 0
                    for child in panel["panels"]:
                        grid = child.get("gridPos", {})
                        width = min(24, grid.get("w", 12))
                        if x + width > 24:
                            x, y, height = 0, y + height, 0
                        child["gridPos"] = dict(x=x, y=y, w=width, h=grid.get("h", 8))
                        x += width
                        height = max(height, child["gridPos"]["h"])
            targets = [target for target in panel.get("targets", []) if target.get("metric") and not target.get("hide")]
            metrics = [target["metric"] for target in targets]
            if len(metrics) == len(set(metrics)):
                result.append(panel)
                continue
            # The legacy datasource maps filter queries by metric name. One target per panel
            # prevents averages, peaks and percentiles of the same metric being mislabeled.
            for index, target in enumerate(targets):
                child = copy.deepcopy(panel)
                if index:
                    next_id += 1
                    child["id"] = next_id
                child["title"] += " / " + target.get("alias", target["refId"]).split(" / ")[0]
                child["targets"] = [target]
                target["isFirst"] = True
                result.append(child)
        return result

    dashboard["panels"] = split_ambiguous_queries(dashboard["panels"])
    for panel in walk(dashboard["panels"]):
        for target in panel.get("targets", []):
            filters = target.get("filters", [])
            previous_grouping = {item["tagk"]: item.get("groupBy", True) for item in filters}
            if filters and all(item.get("type") in ("literal_or", "wildcard") for item in filters):
                tags = dict(target.get("tags", {}))
                for item in filters:
                    if item.get("type") not in ("literal_or", "wildcard"):
                        raise ValueError("Cannot convert compound filter in " + panel["title"])
                    tags[item["tagk"]] = item["filter"]
                target["tags"] = tags
                target.pop("filters", None)
            tags = target.setdefault("tags", {})
            if target.get("metric", "").startswith("navi_sched.") or tags.get("host_ip") in ("[[host]]", "${host}", "$host"):
                tags["host_ip"] = "regexp(^${host:regex}$)"
            if tags.get("container_ip") in ("[[host]]", "${host}"):
                tags["container_ip"] = "regexp(^${host:regex}$)"
            if target.get("tenant") == "asi" and "ip" in tags:
                tags["ip"] = "regexp(^${host:regex}$)"
            if any(value.startswith("regexp(") for value in tags.values()):
                # This KMon plugin cannot map regexp tags back to their target.
                # Its supported filter representation preserves the same query and metric mapping.
                target["filters"] = [
                    dict(tagk=name,
                         type="regexp" if value.startswith("regexp(") else
                              "wildcard" if "[[" in value or "${" in value or "*" in value else "literal_or",
                         filter=value[7:-1] if value.startswith("regexp(") else value,
                         groupBy=previous_grouping.get(name, True))
                    for name, value in sorted(tags.items())]
                # Keep a grouping wildcard when a legacy All=None substitution drops the
                # optional selector. A concrete selection follows it and narrows the same tag.
                target["filters"] = [
                    dict(tagk=name, type="wildcard", filter="*", groupBy=previous_grouping.get(name, True))
                    for name, value in sorted(tags.items()) if value.startswith("[[")
                ] + target["filters"]
            if target.get("cache_instance_percentile"):
                # Keep the one shared Host selector as a filter, but aggregate
                # selected instances by max rather than returning per-host p99s.
                for item in target.get("filters", []):
                    if item["tagk"] in ("host_ip", "container_ip", "physical_host_ip"):
                        item["groupBy"] = False
            if panel.get("description") == "navi_sched_cache_host_list":
                target["alias"] = "$tag_host_ip"
            elif target.get("metric", "").startswith("navi_sched."):
                tags = target.get("tags", {})
                alias = target.get("alias", "")
                if target.get("cache_instance_percentile"):
                    alias = target["cache_percentile_label"] + " / 所选 Host 最大值"
                if target["metric"].startswith("navi_sched.cache."):
                    alias = alias.split(" / $tag_hippo_app")[0]
                for tag, value in sorted(tags.items()):
                    if tag in ("container_ip", "physical_host_ip") or (target.get("cache_instance_percentile") and tag == "host_ip"):
                        continue
                    if ("[[" in value or "${" in value or "*" in value) and "$tag_" + tag not in alias:
                        alias += " / $tag_" + tag
                target["alias"] = alias
            if target.get("tenant") == "asi":
                tags = target.get("tags", {})
                alias = target.get("alias", panel["title"])
                for tag in ("hippo_app", "hippo_role", "ip"):
                    if tag in tags and "$tag_" + tag not in alias:
                        alias += " / $tag_" + tag
                target["alias"] = alias

    rows = dashboard["panels"]
    resources = next((p for p in rows if p["title"] == "Master - 容器资源与健康"), None)
    network_row = next((p for p in rows if p["title"] == "Master - 容器网络"), None)
    if network_row:
        if resources is None:
            raise ValueError("Container network panels require the container resource group")
        start = rows.index(network_row)
        end = next((i for i in range(start + 1, len(rows)) if rows[i]["type"] == "row"), len(rows))
        network_panels = network_row.get("panels", []) + rows[start + 1:end]
        resources.setdefault("panels", []).extend(network_panels)
        del rows[start:end]
        for index, panel in enumerate(resources["panels"]):
            panel["gridPos"] = dict(x=(index % 2) * 12, y=resources.get("gridPos", {}).get("y", 0) + 1 + index // 2 * 8, w=12, h=8)
    if resources is not None:
        scope = "全页共用 Host，All 表示通配。业务 host_ip、container_ip 和 ASI ip 使用同一个 Host 选择，应用与容器角色共同筛选。"
        resources["description"] = scope
        for panel in resources.get("panels", []):
            description = panel.get("description", "")
            for old_scope in (
                    "适用筛选为应用、容器角色、容器 IP。该 ASI 数据源没有 host_ip 标签，物理机 host 筛选仅影响业务指标。",
                    "适用筛选为应用、容器角色、容器 IP。该 ASI 数据源没有 host_ip 标签，业务 host 筛选仅影响业务指标。",
                    "适用筛选为应用、Host、容器角色、容器 IP。Host 与容器 IP 在 ASI 的 ip 标签上取交集，All 表示通配。"):
                description = description.replace(old_scope, "").strip()
            if scope not in description:
                panel["description"] = (description + "\n\n" + scope).strip()
    return repair_cache_query_grouping(dashboard)


if __name__ == '__main__':
    main()

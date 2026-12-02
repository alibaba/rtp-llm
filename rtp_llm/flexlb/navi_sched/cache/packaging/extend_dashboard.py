"""Append cache panels to an exported NaviSched dashboard without changing existing panels."""

import argparse
import copy
import json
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
    variables = dashboard.setdefault('templating', {}).setdefault('list', [])
    for role, title in [('cache_server', '缓存服务端'), ('cache_client', '缓存客户端')]:
        for tag, label in [('hippo_app', 'App'), ('deployment_name', 'Deployment')]:
            name = role + '_' + tag
            if any(v['name'] == name for v in variables):
                raise ValueError('cache selector already exists: ' + name)
            query = f'suggest_tagv(navi_sched.cache.operation_qps,{tag},role={role})(1h-ago)(default)'
            variables.append({'name': name, 'label': title + ' ' + label, 'type': 'query',
                'query': query, 'definition': query, 'datasource': None, 'refresh': 1,
                'multi': False, 'includeAll': True, 'allValue': 'None',
                'current': {'text': 'All', 'value': '$__all', 'selected': True},
                'options': [{'text': 'All', 'value': '$__all', 'selected': True},
                            {'text': '*', 'value': '*', 'selected': False}]})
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
                tags = {'role': role, 'hippo_app': '[['+role+'_hippo_app]]',
                        'deployment_name': '[['+role+'_deployment_name]]'}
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


def configure_cache_filters(original):
    """Update only cache queries/selectors, keeping unrelated dashboard content intact."""
    dashboard = copy.deepcopy(original)
    if dashboard.get("uid") != "navi-sched-online":
        raise ValueError("expected the NaviSched dashboard")
    variables = dashboard.setdefault("templating", {}).setdefault("list", [])
    # Use the shared application selector. Cache runtimes publish role.alive
    # with their actual role so the existing App suggestion also discovers them.
    variables[:] = [v for v in variables if v["name"] not in
                    ("cache_server_hippo_app", "cache_client_hippo_app")]
    for role, title in (("cache_server", "缓存服务端"), ("cache_client", "缓存客户端")):
        scopes = [("hippo_app", "[[app]]"), ("role", role)]
        for tag, label, multi in [("deployment_name", "Deployment", False),
                                  ("host_ip", "Host", True),
                                  ("hippo_role", "容器角色", True),
                                  ("container_ip", "容器 IP", True),
                                  ("physical_host_ip", "物理机 IP", True),
                                  ("operation", "操作", True),
                                  ("status", "状态", True)]:
            name = role + "_" + tag
            metric = "navi_sched.cache.operation_qps" if tag in ("operation", "status") else "navi_sched.role.alive"
            # Status is scoped by operation; operation remains available even
            # when the selected status has no matching samples.
            query = "suggest_tagv(" + metric + "," + tag + "," + ",".join(
                k + "=" + v for k, v in scopes) + ")(1h-ago)(default)"
            existing = next((v for v in variables if v["name"] == name), None)
            variable = {"name": name, "label": title + " " + label, "type": "query",
                        "query": query, "definition": query, "datasource": None, "refresh": 1,
                        "multi": multi, "includeAll": True, "allValue": "None",
                        "current": {"text": "All", "value": "$__all", "selected": True},
                        "options": [{"text": "All", "value": "$__all", "selected": True},
                                    {"text": "*", "value": "*", "selected": False}]}
            if existing is None:
                variables.append(variable)
            else:
                # Preserve the user selection while updating the query contract.
                variable["current"] = copy.deepcopy(existing.get("current", variable["current"]))
                existing.clear()
                existing.update(variable)
            if tag != "status":
                scopes.append((tag, "[[" + name + "]]"))
        def configure(panels):
            for panel in panels:
                for target in panel.get("targets", []):
                    if not target.get("metric", "").startswith("navi_sched.cache."):
                        continue
                    if target.get("tags", {}).get("role") != role:
                        continue
                    tags = {"role": role, "hippo_app": "[[app]]"}
                    for tag in ("deployment_name", "host_ip", "hippo_role", "container_ip", "physical_host_ip"):
                        tags[tag] = "[[" + role + "_" + tag + "]]"
                    if target["metric"] not in ("navi_sched.cache.budget_bytes", "navi_sched.cache.remaining_bytes"):
                        for tag in ("operation", "status"):
                            tags[tag] = "[[" + role + "_" + tag + "]]"
                    target["tags"] = tags
                    # Expose the identity of every returned series in the legend.
                    prefix = target.get("alias", "").split(" / ")[0]
                    target["alias"] = prefix + " / $tag_hippo_app / $tag_deployment_name / $tag_host_ip"
                    if "operation" in tags:
                        target["alias"] += " / operation=$tag_operation / status=$tag_status"
                configure(panel.get("panels", []))
        configure(dashboard.get("panels", []))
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
    args.output.write_text(json.dumps(dashboard, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

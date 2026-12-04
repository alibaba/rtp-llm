"""Aggregate selected dashboard scopes without changing metric semantics.

Pure JSON transformation: callers own validation and publishing. This shared tool
has no dependency on an application or a service client.
"""
import argparse
import copy
import json
from pathlib import Path
import re


def aggregate_selected_scope(original):
    """Use variables only as filters and remove their labels from legends.

    Preserve business dimensions such as status, reason and operation. The
    datasource uses filters instead of tags whenever filters are nonempty, and
    groupByVariable overrides groupBy; both fields therefore need attention.
    This transformation does not add tags whose metric schema is unknown.
    """
    dashboard = copy.deepcopy(original)
    variables = {v['name'] for v in dashboard.get('templating', {}).get('list', [])}
    selector_tags = {'hippo_app', 'deployment_name', 'host_ip', 'container_ip',
                     'ip', 'bucket_id', 'residual_bucket', 'hippo_role'}

    def walk(panels):
        for panel in panels:
            yield panel
            yield from walk(panel.get('panels', []))

    for panel in walk(dashboard.get('panels', [])):
        for target in panel.get('targets', []):
            filters = target.get('filters', [])
            selected_tags = set()
            for entry in filters:
                references = {a or b for a, b in re.findall(
                    r'\[\[([^\]]+)\]\]|\$\{([^}:]+)(?::[^}]+)?\}', str(entry.get('filter', '')))}
                if references & variables:
                    selected_tags.add(entry['tagk'])
            target['filters'] = [entry for entry in filters if not (
                entry.get('tagk') in selected_tags
                and entry.get('type') == 'wildcard' and entry.get('filter') == '*')]
            aggregated_tags = selector_tags | selected_tags
            for entry in target['filters']:
                if entry.get('tagk') in aggregated_tags:
                    entry['groupBy'] = False
                    entry.pop('groupByVariable', None)
            alias = target.get('alias', '')
            # Keep descriptive text and meaningful business labels in each part.
            for tag in aggregated_tags:
                alias = re.sub(r'\$tag_' + re.escape(tag) + r'\b', '', alias)
            parts = [part.strip(' /,;:-') for part in alias.split('/')]
            target['alias'] = ' / '.join(part for part in parts if part) or panel.get('title', target.get('metric', ''))
        if panel.get('targets') and panel.get('type') != 'table-old':
            panel['title'] = panel.get('title', '').replace('单机', '所选节点').replace('（按部署聚合）', '（所选范围）')
        heartbeat_table = (panel.get('type') == 'table-old'
                           and panel.get('title') in {'活跃主机', '所选范围活跃实例数', '所选范围心跳实例数'}
                           and panel.get('targets')
                           and all(target.get('metric') == 'navi_sched.role.alive'
                                   for target in panel['targets']))
        if heartbeat_table:
            panel['title'] = '所选范围心跳实例数'
            panel['description'] = ('对所选范围内的 role.alive 上报值求和。仅统计该绘图时间桶有心跳样本的实例，'
                                    '不代表全部进程数或历史 Host 去重数。')
            panel['columns'] = [{'text': 'Current', 'value': 'current'}]
            panel['styles'] = [
                {'alias': '指标', 'pattern': 'Metric', 'type': 'string'},
                {'alias': '心跳实例数', 'pattern': 'Current', 'type': 'number',
                 'unit': 'short', 'decimals': 0}]
            for target in panel.get('targets', []):
                target['alias'] = '心跳实例数'
                target['aggregator'] = 'sum'
        elif panel.get('type') == 'row':
            panel['title'] = panel.get('title', '').replace('单机', '所选节点')
    return dashboard



def bind_verified_container_roles(original, verified_targets):
    """Bind the existing role selector only for targets with real tag evidence.

    Callers verify single-App and native App-All equivalence plus concrete role
    positive/negative queries. A tenant schema listing hippo_role is not enough:
    the metric must return a real, nonempty role value.
    """
    dashboard = copy.deepcopy(original)
    variables = {variable['name'] for variable in dashboard.get('templating', {}).get('list', [])}
    if 'master_pod_role' not in variables:
        raise ValueError('The existing container role selector is required')
    remaining = set(verified_targets)
    expected = dict(tagk='hippo_role', type='wildcard', filter='[[master_pod_role]]', groupBy=False)

    def walk(panels):
        for panel in panels:
            yield panel
            yield from walk(panel.get('panels', []))

    for panel in walk(dashboard.get('panels', [])):
        for index, target in enumerate(panel.get('targets', [])):
            key = (panel.get('id'), index)
            if key not in remaining:
                continue
            filters = target.get('filters', [])
            existing = [entry for entry in filters if entry.get('tagk') == 'hippo_role']
            if existing and existing != [expected]:
                raise ValueError('Conflicting container role filter for ' + str(key))
            if not existing:
                target.setdefault('filters', []).append(copy.deepcopy(expected))
            target.setdefault('tags', {})['hippo_role'] = '[[master_pod_role]]'
            remaining.remove(key)
    if remaining:
        raise ValueError('Verified targets are missing from the dashboard: ' + str(sorted(remaining)))
    return dashboard


def configure_enumerated_app_scope(original):
    """Use Grafana's native All-options expansion, with an empty-set-safe filter."""
    dashboard = copy.deepcopy(original)
    app = next(v for v in dashboard.get('templating', {}).get('list', []) if v['name'] == 'app')
    if not app.get('query', '').startswith('suggest_tagv(navi_sched.role.alive,hippo_app)'):
        raise ValueError('App must enumerate the existing NaviSched alive metric')
    app['allValue'] = None
    app['description'] = 'All 展开 NaviSched alive 指标的实际候选应用；候选未初始化时为空集合，不查询全公司 ASI。'

    def walk(panels):
        for panel in panels:
            yield panel
            yield from walk(panel.get('panels', []))

    for panel in walk(dashboard.get('panels', [])):
        for target in panel.get('targets', []):
            selectors = [entry for entry in target.get('filters', [])
                         if entry.get('tagk') == 'hippo_app'
                         and re.search(r'\[\[app\]\]|\$\{app(?::[^}]+)?\}', str(entry.get('filter', '')))]
            value = target.get('tags', {}).get('hippo_app', '')
            if re.search(r'\[\[app\]\]|\$\{app(?::[^}]+)?\}', value):
                if not selectors:
                    raise ValueError('Explicit App filter required for ' + panel.get('title', 'panel'))
                target['tags']['hippo_app'] = 'regexp(^${app:regex}$)'
            for entry in selectors:
                entry['type'] = 'regexp'
                entry['filter'] = '^${app:regex}$'
    return dashboard


def standardize_monitoring_dashboard(original):
    return aggregate_selected_scope(configure_enumerated_app_scope(original))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    document = json.loads(args.input.read_text())
    if 'dashboard' in document:
        document['dashboard'] = standardize_monitoring_dashboard(document['dashboard'])
    else:
        document = standardize_monitoring_dashboard(document)
    args.output.write_text(json.dumps(document, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()

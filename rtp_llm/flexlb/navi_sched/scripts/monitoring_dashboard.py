"""Preserve explicitly named dimensions when optional dashboard selectors are All.

Pure JSON transformation: callers own validation and publishing. This shared tool
has no dependency on an application or a service client.
"""
import argparse
import copy
import json
from pathlib import Path
import re


def repair_optional_selector_grouping(original):
    """Add only missing grouping anchors for dimensions used by the legend.

    KMon removes a selector filter whose substitution is the sentinel 'None'.
    A preceding wildcard grouping anchor keeps that dimension in the response;
    the original selector remains after it and must still narrow concrete values.
    Other filter semantics and graph configuration are unchanged.
    """
    dashboard = copy.deepcopy(original)
    optional = {v['name'] for v in dashboard.get('templating', {}).get('list', [])
                if v.get('includeAll') and v.get('allValue') == 'None'}

    def walk(panels):
        for panel in panels:
            yield panel
            yield from walk(panel.get('panels', []))

    for panel in walk(dashboard.get('panels', [])):
        for target in panel.get('targets', []):
            named = set(re.findall(r'\$tag_([A-Za-z0-9_]+)', target.get('alias', '')))
            filters = target.get('filters', [])
            needed = set()
            for entry in filters:
                if not entry.get('groupBy') or entry.get('tagk') not in named:
                    continue
                references = {a or b for a, b in re.findall(
                    r'\[\[([^\]]+)\]\]|\$\{([^}:]+)(?::[^}]+)?\}', str(entry.get('filter', '')))}
                if references & optional:
                    needed.add(entry['tagk'])
            for tag in sorted(needed):
                # An existing unconditional grouping filter is already enough.
                if any(entry.get('tagk') == tag and entry.get('groupBy')
                       and not re.search(r'\[\[|\$\{', str(entry.get('filter', '')))
                       for entry in filters):
                    continue
                filters.insert(0, dict(tagk=tag, type='wildcard', filter='*', groupBy=True))
            if needed:
                target['filters'] = filters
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
    return repair_optional_selector_grouping(configure_enumerated_app_scope(original))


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

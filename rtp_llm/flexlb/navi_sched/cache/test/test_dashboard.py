import copy
import json
import subprocess
import sys
import tempfile
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('cache_dashboard', Path(__file__).parents[1]/'packaging/extend_dashboard.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def dashboard():
    names = ['app', 'deployment', 'master_deployment', 'client_deployment',
             'client_host', 'host', 'bucket', 'residual_bucket',
             'master_pod_role', 'master_pod_ip']
    return {'uid': 'navi-sched-online', 'version': 118,
            'panels': [{'id': 2, 'title': 'scheduler', 'type': 'row',
                        'gridPos': {'y': 10, 'h': 1}, 'panels': [
                            {'id': 900, 'title': 'existing query',
                             'targets': [{'metric': 'unchanged', 'tags': {'host_ip': '[[host]]'}}]}]}],
            'templating': {'list': [
                {'name': name, 'query': 'original '+name, 'definition': 'original '+name,
                 'multi': name in ('host', 'client_host', 'master_pod_role', 'master_pod_ip'),
                 'includeAll': True, 'current': {'value': 'selected-'+name},
                 'options': [{'value': 'selected-'+name}]} for name in names]}}


class DashboardTest(unittest.TestCase):
    def test_session_end_quota_panel_does_not_claim_all_sessions_failed(self):
        result = module.configure_cache_observability(module.extend_dashboard(dashboard()))
        row = next(p for p in result['panels'] if p['title'] == '缓存服务端')
        panel = next(p for p in row['panels'] if p['title'] == '会话结束 Quota 回收 QPS')
        panel_id = panel['id']
        panel['title'] = '失败会话 Quota 回收 QPS'
        repaired = module.configure_cache_observability(result)
        row = next(p for p in repaired['panels'] if p['title'] == '缓存服务端')
        matches = [p for p in row['panels'] if p['title'] == '会话结束 Quota 回收 QPS']
        self.assertEqual(1, len(matches))
        self.assertEqual(panel_id, matches[0]['id'])
        self.assertIn('正常和异常', matches[0]['description'])
        self.assertNotIn('失败会话 Quota 回收 QPS', [p['title'] for p in row['panels']])

    def test_appends_cache_panels_without_new_variables_or_changed_scheduler_panels(self):
        original = dashboard()
        before = copy.deepcopy(original)
        result = module.extend_dashboard(original)
        self.assertEqual(before, original)
        self.assertEqual(before['panels'], result['panels'][:1])
        self.assertEqual(before['templating'], result['templating'])
        self.assertEqual(118, result['version'])
        self.assertEqual(['缓存服务端', '缓存客户端'], [p['title'] for p in result['panels'][1:]])
        ids = [p['id'] for row in result['panels'][1:] for p in [row, *row['panels']]]
        self.assertGreater(len(ids), 30)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertGreater(min(ids), 900)
        with self.assertRaisesRegex(ValueError, 'already exist'):
            module.extend_dashboard(result)

    def test_preserves_existing_variables_and_reuses_shared_selectors(self):
        original = dashboard()
        old = module.extend_dashboard(original)
        for role in ('cache_server', 'cache_client'):
            for tag in ('hippo_app', 'deployment_name', 'host_ip', 'hippo_role',
                        'container_ip', 'physical_host_ip', 'operation', 'status'):
                old['templating']['list'].append({'name': role+'_'+tag, 'query': 'legacy'})
        for row in old['panels'][1:]:
            for panel in row['panels']:
                for target in panel['targets']:
                    role = target['tags']['role']
                    target['tags'] = {'role': role, 'host_ip': '[['+role+'_host_ip]]'}
        before = copy.deepcopy(old)
        result = module.configure_cache_filters(old)
        self.assertEqual(before, old)
        self.assertEqual(original['panels'][0], result['panels'][0])
        self.assertEqual(before['templating'], result['templating'])
        self.assertEqual(118, result['version'])
        for row in result['panels'][1:]:
            for panel in row['panels']:
                for target in panel['targets']:
                    tags = target['tags']
                    server = tags['role'] == 'cache_server'
                    self.assertEqual('regexp(^${app:regex}$)', tags['hippo_app'])
                    self.assertEqual('[[deployment]]', tags['deployment_name'])
                    self.assertEqual('[[host]]', tags['host_ip'])
                    self.assertEqual('[[master_pod_role]]', tags['hippo_role'])
                    self.assertEqual('[[host]]', tags['container_ip'])
                    self.assertNotIn('physical_host_ip', tags)
                    filters = {item['tagk']: item for item in target['filters']}
                    self.assertEqual('wildcard', filters['host_ip']['type'])
                    self.assertEqual('[[host]]', filters['host_ip']['filter'])
                    if panel.get('description') == 'navi_sched_cache_host_list':
                        self.assertEqual('navi_sched.role.alive', target['metric'])
                        self.assertEqual('$tag_host_ip', target['alias'])
                        self.assertGreaterEqual(target['aggregateNumber'], 1500)
                        link = panel['styles'][0]['linkUrl']
                        self.assertTrue(link.startswith('/d/navi-sched-online/'))
                        self.assertIn('${app:queryparam}', link)
                        self.assertEqual(1, link.count('var-host='))
                        self.assertIn('var-host=${__cell:raw}', link)
                        continue
                    self.assertNotIn('$tag_host_ip', target['alias'])
                    self.assertFalse(filters['host_ip']['groupBy'])
                    self.assertNotIn('$tag_container_ip', target['alias'])
                    if 'cache_fixed_tags' in target:
                        for k, v in target['cache_fixed_tags'].items():
                            self.assertEqual(v, tags[k])
                    elif target['metric'].endswith(('budget_bytes', 'remaining_bytes')):
                        self.assertNotIn('operation', tags)
                        self.assertNotIn('status', tags)
                    else:
                        self.assertEqual('*', tags['operation'])
                        self.assertEqual('*', tags['status'])
                        self.assertIn('operation=$tag_operation / status=$tag_status', target['alias'])
        self.assertEqual(result, module.configure_cache_filters(result))

    def test_operation_views_use_chunk_put_and_separate_logical_calls_and_removal_reasons(self):
        result = module.extend_dashboard(dashboard())
        panels = {p['title']: p for row in result['panels'][1:] for p in row['panels']}
        for name in ('Chunk 写入 QPS', 'Chunk 写入吞吐', 'Chunk 写入服务端处理延迟', 'Chunk 大小'):
            self.assertEqual('0', panels[name]['targets'][0]['tags']['operation'])
        self.assertEqual('eviction', panels['淘汰记录 QPS']['targets'][0]['tags']['reason'])
        self.assertEqual('delete', panels['回收记录 QPS']['targets'][0]['tags']['reason'])
        for name, action in [('写入端到端延迟', '0'), ('拉取端到端延迟', '2')]:
            target = panels[name]['targets'][0]
            self.assertTrue(target['metric'].endswith('client_operation_latency_ms'))
            self.assertEqual(action, target['tags']['operation'])
        self.assertNotIn('操作 QPS', panels)
        self.assertIn('读取成功 Chunk 数', panels)
        self.assertIn('读取成功 Key 总大小', panels)
        variables = {v['name']: v for v in result['templating']['list']}
        self.assertEqual(dashboard()['templating']['list'][0]['multi'], variables['app']['multi'])
        self.assertEqual(next(v for v in dashboard()['templating']['list'] if v['name']=='master_pod_role'), variables['master_pod_role'])
        self.assertEqual(next(v for v in dashboard()['templating']['list'] if v['name']=='host'), variables['host'])

    def test_internal_reads_have_separate_operation_views_and_shared_host_scope(self):
        result = module.extend_dashboard(dashboard())
        client = next(row for row in result['panels'] if row['title'] == '缓存客户端')
        panels = {p['title']: p for p in client['panels']}
        for prefix, operation in [('内部索引读取', '16'), ('旧版整 Key 回退读取', '17')]:
            for suffix, metric, unit in [(' QPS', 'client_operation_qps', 'ops'),
                                          ('吞吐', 'client_payload_bytes_per_second', 'Bps'),
                                          ('端到端延迟', 'client_operation_latency_ms', 'ms')]:
                panel = panels[prefix + suffix]
                target = panel['targets'][0]
                self.assertEqual('navi_sched.cache.' + metric, target['metric'])
                self.assertEqual(operation, target['tags']['operation'])
                self.assertEqual(unit, panel['yaxes'][0]['format'])
                self.assertEqual('cache_client', target['tags']['role'])
                self.assertIn('不是物理 GET 总字节', panel['description'])
                host = next(f for f in target['filters'] if f['tagk'] == 'host_ip')
                self.assertEqual('wildcard', host['type'])
                self.assertEqual('[[host]]', host['filter'])
                self.assertFalse(any(f['tagk'] in ('key_hash', 'lineage') for f in target['filters']))
        self.assertEqual('2', panels['有效读取吞吐']['targets'][0]['tags']['operation'])

    def test_storage_accounting_descriptions_do_not_change_queries_or_host_selectors(self):
        with patch.object(module, 'describe_storage_accounting'):
            before = module.extend_dashboard(dashboard())
        after = module.extend_dashboard(dashboard())
        original = copy.deepcopy(after)
        server = next(row for row in after['panels'] if row['title'] == '缓存服务端')
        panels = {panel['title']: panel for panel in server['panels']}
        for name in ('缓存容量', '已用缓存', '缓存利用率'):
            self.assertIn('charge', panels[name]['description'])
            self.assertIn('quota reservation', panels[name]['description'])
            self.assertIn('不是 RSS', panels[name]['description'])
        for name in ('回收字节吞吐', '淘汰字节吞吐'):
            self.assertIn('Entry.bytes.size()', panels[name]['description'])
            self.assertIn('回收字节为 0', panels[name]['description'])
            self.assertIn('不能用它与 used 的变化闭合库存', panels[name]['description'])
        client = next(row for row in after['panels'] if row['title'] == '缓存客户端')
        pending = next(panel for panel in client['panels'] if panel['title'] == '本客户端未删除 Key 总大小')
        self.assertIn('其他客户端、多副本', pending['description'])
        self.assertIn('不能与本图直接相减', pending['description'])
        for row in after['panels']:
            for panel in row.get('panels', []):
                module.describe_storage_accounting(panel, 'cache_server' if row['title'] == '缓存服务端' else 'cache_client')
        self.assertEqual(original, after)  # Description application is idempotent.
        def remove_descriptions(value):
            if isinstance(value, dict):
                return {key: remove_descriptions(item) for key, item in value.items() if key != 'description'}
            if isinstance(value, list):
                return [remove_descriptions(item) for item in value]
            return value
        # This compares complete targets, variables, units, grouping and layout.
        self.assertEqual(remove_descriptions(before), remove_descriptions(after))

    def test_delete_requests_include_absent_keys_and_failures(self):
        result = module.extend_dashboard(dashboard())
        panels = {panel['title']: panel for row in result['panels'] if row.get('description') == 'navi_sched_cache'
                  for panel in row['panels']}
        for name in ('回收 Key 请求 QPS', '回收 Key 端到端延迟', '删除 Key 请求 QPS', '删除 Key 服务端处理延迟'):
            with self.subTest(panel=name):
                target, = panels[name]['targets']
                self.assertEqual('3', target['tags']['operation'])
                self.assertNotIn('status', target['tags'])
                self.assertNotIn('status', {item['tagk'] for item in target['filters']})
                self.assertEqual({'operation': '3'}, target['cache_fixed_tags'])

    def test_rejects_missing_shared_selectors_instead_of_creating_more(self):
        original = dashboard()
        original['templating']['list'] = [v for v in original['templating']['list'] if v['name'] != 'host']
        with self.assertRaisesRegex(ValueError, 'missing shared NaviSched selectors: host'):
            module.extend_dashboard(original)

    def test_preserves_public_legacy_references_and_links(self):
        original = dashboard()
        original['panels'][0]['panels'][0]['targets'][0]['tags']['host_ip'] = '[[client_host]]'
        original['links'] = [{'url': '?var-host=${client_host}&x=$client_host'}]
        result = module.extend_dashboard(original)
        self.assertEqual(original['panels'], result['panels'][:1])
        self.assertEqual(original['links'], result['links'])
        self.assertEqual(original['templating'], result['templating'])

    def test_cache_standardization_preserves_public_resource_and_network_groups(self):
        original = module.extend_dashboard(dashboard())
        original['panels'].insert(0, {
            'id': 1901, 'title': 'Master - 容器资源与健康', 'type': 'row',
            'description': 'public resource scope',
            'gridPos': {'x': 0, 'y': 0, 'w': 24, 'h': 1}, 'panels': []})
        original['panels'].extend([
            {'id': 1902, 'title': 'Master - 容器网络', 'type': 'row', 'panels': []},
            {'id': 1903, 'title': 'Master 网络收发带宽', 'type': 'graph',
             'targets': [{'metric': 'pod.network', 'tenant': 'asi', 'alias': '接收',
                          'tags': {'hippo_app': '[[app]]', 'hippo_role': '[[master_pod_role]]',
                                   'ip': '[[master_pod_ip]]'}}]},
        ])
        before = copy.deepcopy(original)
        result = module.standardize_dashboard(original)
        self.assertEqual(before, original)
        self.assertEqual(before, result)

    def test_cache_uses_shared_host_without_deleting_existing_variables_or_links(self):
        original = dashboard()
        original['links'] = [{'url': '?${app:queryparam}&${master_pod_ip:queryparam}&${host:queryparam}'}]
        result = module.extend_dashboard(original)
        self.assertEqual(original['templating'], result['templating'])
        self.assertEqual(original['links'], result['links'])
        for row in result['panels'][1:]:
            for panel in row['panels']:
                for target in panel.get('targets', []):
                    if target.get('metric', '').startswith('navi_sched.cache.'):
                        self.assertNotIn('$tag_host_ip', target['alias'])
                        self.assertNotIn('$tag_container_ip', target['alias'])

    def test_request_percentiles_use_summary_scalars_and_max_not_gauge_quantiles(self):
        result = module.extend_dashboard(dashboard())
        rows = {row['title']: row for row in result['panels'][1:]}
        for title, family in [('缓存客户端', 'client_operation_latency_distribution_ms'),
                              ('缓存服务端', 'operation_latency_distribution_ms')]:
            row = rows[title]
            tails = [p for p in row['panels'] if '实例 P95/P99 最大值' in p['title']]
            self.assertEqual(3, len(tails))
            self.assertEqual({'0', '2', '3'}, {p['targets'][0]['tags']['operation'] for p in tails})
            for panel in tails:
                self.assertEqual('ms', panel['yaxes'][0]['format'])
                self.assertTrue(panel['legend']['max'])
                self.assertFalse(panel['legend']['avg'])
                self.assertIn('不是合并请求后的全局分位数', panel['description'])
                self.assertEqual(['A', 'B'], [t['refId'] for t in panel['targets']])
                self.assertEqual(2, len({t['alias'] for t in panel['targets']}))
                for target, percentile in zip(panel['targets'], ('p95', 'p99')):
                    self.assertEqual('navi_sched.cache.' + family + '.' + percentile, target['metric'])
                    self.assertEqual('max', target['aggregator'])
                    self.assertEqual('max', target['downsampleAggregator'])
                    self.assertEqual('none', target['downsampleFillPolicy'])
                    self.assertEqual('20s', target['downsampleInterval'])
                    self.assertTrue(target['cache_instance_percentile'])
                    filters = {f['tagk']: f for f in target['filters']}
                    for tag in ('host_ip', 'container_ip'):
                        self.assertEqual('[[host]]', filters[tag]['filter'])
                        self.assertFalse(filters[tag]['groupBy'])
                        self.assertNotIn('$tag_' + tag, target['alias'])
                    self.assertEqual('regexp(^${app:regex}$)', target['tags']['hippo_app'])
                    self.assertIn('所选 Host 最大值', target['alias'])
                    if target['tags']['operation'] == '3':
                        self.assertNotIn('status', target['tags'])
                        self.assertIn('一次请求可回收多个 Chunk', panel['description'])
                    else:
                        self.assertEqual('0', target['tags']['status'])
            # Existing mean views continue to query the original Gauge family.
            means = [t for p in row['panels'] for t in p.get('targets', [])
                     if t['metric'].endswith('operation_latency_ms')]
            self.assertTrue(means)
            self.assertTrue(all(t['aggregator'] == 'global_avg' for t in means))
        self.assertEqual(result, module.configure_cache_filters(result))

    def test_call_failure_diagnostics_keep_host_scope_and_distinguishable_reason_ec(self):
        result = module.extend_dashboard(dashboard())
        client = next(row for row in result['panels'] if row['title'] == '缓存客户端')
        diagnostics = [panel for panel in client['panels']
                       if panel['targets'][0]['metric'] == 'navi_sched.cache.call_failure_qps']
        self.assertEqual(6, len(diagnostics))
        self.assertEqual(set('012345'), {panel['targets'][0]['tags']['operation'] for panel in diagnostics})
        for panel in diagnostics:
            target = panel['targets'][0]
            self.assertEqual('ops', panel['yaxes'][0]['format'])
            self.assertEqual('sum', target['aggregator'])
            self.assertEqual('100', target['tags']['status'])
            self.assertEqual('cache_client', target['tags']['role'])
            self.assertEqual('regexp(^${app:regex}$)', target['tags']['hippo_app'])
            self.assertEqual('[[deployment]]', target['tags']['deployment_name'])
            filters = {entry['tagk']: entry for entry in target['filters']}
            for tag in ('host_ip', 'container_ip'):
                self.assertEqual('wildcard', filters[tag]['type'])
                self.assertEqual('[[host]]', filters[tag]['filter'])
            for tag in ('failure_reason', 'navi_ec'):
                self.assertTrue(filters[tag]['groupBy'])
                self.assertEqual('*', filters[tag]['filter'])
                self.assertEqual(1, target['alias'].count('$tag_' + tag))
            self.assertEqual(0, target['alias'].count('$tag_host_ip'))
            self.assertNotIn('$tag_container_ip', target['alias'])
            self.assertIn('不是最终业务失败', panel['description'])
        # The reason/ec cardinality is exclusive to the new metric, not the old
        # physical operation counters or final API-success/failure counters.
        for row in result['panels'][1:]:
            for panel in row['panels']:
                for target in panel['targets']:
                    if target['metric'].endswith('operation_qps'):
                        self.assertNotIn('failure_reason', target['tags'])
                        self.assertNotIn('navi_ec', target['tags'])
        self.assertEqual(result, module.configure_cache_filters(result))

    def test_cache_grouping_repair_preserves_other_content_and_optional_filters(self):
        edited = module.extend_dashboard(dashboard())
        def walk(panels):
            for panel in panels:
                yield panel
                yield from walk(panel.get('panels', []))
        # Reproduce the observed v140 normalization: selected-tag filters only,
        # removed duplicate container tags, all groupBy flags reset to True.
        for panel in walk(edited['panels']):
            for target in panel.get('targets', []):
                if not target.get('metric', '').startswith('navi_sched.cache.'):
                    continue
                for name in ('container_ip', 'hippo_role'):
                    target['tags'].pop(name, None)
                target['filters'] = [dict(tagk=name, filter=value[7:-1] if value.startswith('regexp(') else value,
                                          type='regexp' if value.startswith('regexp(') else 'wildcard', groupBy=True)
                                     for name, value in target['tags'].items()]
        before = copy.deepcopy(edited)
        repaired = module.repair_cache_query_grouping(edited)
        self.assertEqual(before, edited)
        self.assertEqual(before['templating'], repaired['templating'])
        old_panels = {p['id']: p for p in walk(before['panels'])}
        new_panels = {p['id']: p for p in walk(repaired['panels'])}
        self.assertEqual(set(old_panels), set(new_panels))
        for identifier, panel in old_panels.items():
            for old, new in zip(panel.get('targets', []), new_panels[identifier].get('targets', [])):
                if not old.get('metric', '').startswith('navi_sched.cache.'):
                    self.assertEqual(old, new)
                    continue
                self.assertEqual(old['tags'], new['tags'])
                self.assertEqual(old.get('cache_fixed_tags'), new.get('cache_fixed_tags'))
                self.assertEqual(1, sum(f['tagk']=='hippo_app' and f['filter']=='*' for f in new['filters']))
                self.assertTrue(any(f['tagk']=='hippo_app' and f['filter']=='^${app:regex}$' for f in new['filters']))
                self.assertTrue(any(f['tagk']=='deployment_name' and f['filter']==old['tags']['deployment_name']
                                    for f in new['filters']))
                self.assertFalse(next(f['groupBy'] for f in new['filters'] if f['tagk']=='deployment_name'))
                self.assertNotIn('$tag_deployment_name', new['alias'])
                self.assertNotIn('$tag_hippo_role', new['alias'])
                self.assertEqual(1, new['alias'].count('$tag_hippo_app'))
                summary = new.get('cache_instance_percentile', False)
                self.assertEqual(0, new['alias'].count('$tag_host_ip'))
                self.assertFalse(next(f['groupBy'] for f in new['filters'] if f['tagk']=='host_ip'))
        self.assertEqual(repaired, module.repair_cache_query_grouping(repaired))

    def test_cache_overviews_aggregate_selected_hosts_without_changing_statistics(self):
        original = module.extend_dashboard(dashboard())
        # Simulate the saved forced-IP presentation while preserving selectors.
        for row in original['panels']:
            for panel in row.get('panels', []):
                for target in panel.get('targets', []):
                    if target.get('metric', '').startswith('navi_sched.cache.'):
                        for item in target.get('filters', []):
                            if item['tagk'] == 'host_ip':
                                item['groupBy'] = True
                        target['alias'] += ' / $tag_host_ip'
        before = copy.deepcopy(original)
        result = module.repair_cache_query_grouping(original)
        self.assertEqual(before, original)
        self.assertEqual(before['templating'], result['templating'])
        targets = []
        for old_row, new_row in zip(before['panels'], result['panels']):
            for old, new in zip(old_row.get('panels', []), new_row.get('panels', [])):
                if new.get('description') == 'navi_sched_cache_host_list':
                    self.assertEqual(old, new)
                for old_target, target in zip(old.get('targets', []), new.get('targets', [])):
                    if not target.get('metric', '').startswith('navi_sched.cache.'):
                        self.assertEqual(old_target, target)
                        continue
                    targets.append(target)
                    for field in ('metric', 'tags', 'aggregator', 'downsampleAggregator', 'granularity', 'aggregateNumber'):
                        self.assertEqual(old_target.get(field), target.get(field))
                    host = next(item for item in target['filters'] if item['tagk'] == 'host_ip')
                    self.assertFalse(host['groupBy'])
                    self.assertEqual('[[host]]', host['filter'])
                    self.assertNotIn('$tag_host_ip', target['alias'])
                    self.assertIn('$tag_hippo_app', target['alias'])
                    if target['metric'].endswith('utilization_pct'):
                        self.assertEqual('global_avg', target['aggregator'])
                        self.assertIn('算术平均', new['description'])
        self.assertTrue(targets)
        self.assertEqual(result, module.repair_cache_query_grouping(result))
        # Regenerating the full board must not restore forced Host expansion.
        regenerated = module.standardize_dashboard(result)
        for row in regenerated['panels']:
            for panel in row.get('panels', []):
                for target in panel.get('targets', []):
                    if target.get('metric', '').startswith('navi_sched.cache.'):
                        self.assertFalse(next(item['groupBy'] for item in target['filters'] if item['tagk']=='host_ip'))

    def test_cache_standardization_never_rewrites_public_resource_or_single_host_intent(self):
        original = dashboard()
        target = original['panels'][0]['panels'][0]['targets'][0]
        target['filters'] = [dict(tagk='host_ip', type='regexp', filter='^${host:regex}$', groupBy=False)]
        original['panels'].append(dict(id=1000, type='row', title='Master - 容器资源与健康', panels=[
            dict(id=1001, title='quota', targets=[dict(metric='pod_cpu_quota', tenant='asi', tags={'ip':'[[host]]'},
                aggregator='max', downsampleAggregator='avg', filters=[dict(tagk='ip',type='regexp',filter='^${host:regex}$',groupBy=True)],alias='配额 / $tag_ip')])]))
        self.assertEqual(original, module.standardize_dashboard(original))

    def test_noncache_same_metric_targets_are_not_split_or_remapped(self):
        original = dashboard()
        original['panels'][0]['panels'] = [{
            'id': 901, 'title': 'CPU', 'type': 'graph',
            'gridPos': {'x': 0, 'y': 1, 'w': 12, 'h': 8},
            'targets': [{'metric': 'cpu', 'refId': 'A', 'aggregator': 'avg', 'alias': '平均',
                         'tags': {'host_ip': '[[host]]'}},
                        {'metric': 'cpu', 'refId': 'B', 'aggregator': 'max', 'alias': '峰值',
                         'tags': {'host_ip': '[[host]]'}}]}]
        self.assertEqual(original, module.standardize_dashboard(original))

    def test_existing_selector_queries_definitions_and_current_values_are_read_only(self):
        original = dashboard()
        for variable in original['templating']['list']:
            variable.update(allValue='None', regex='original regex', refresh=2,
                            definition='original definition '+variable['name'])
        before = copy.deepcopy(original)
        result = module.extend_dashboard(original)
        self.assertEqual(before['templating'], result['templating'])
        self.assertEqual(before, original)
        updated = module.configure_cache_filters(result)
        self.assertEqual(before['templating'], updated['templating'])
        self.assertEqual(before['panels'], updated['panels'][:1])

    def test_all_cache_entrypoints_preserve_complete_public_configuration(self):
        original = dashboard()
        original.update(links=[{'url': '?var-host=${client_host}&${app:queryparam}'}],
                        time={'from': 'now-3h', 'to': 'now'},
                        annotations={'list': [{'name': 'user note', 'enable': True}]})
        original['panels'].extend([
            {'id': 2100, 'type': 'row', 'title': 'Master - 容器资源与健康',
             'collapsed': False, 'description': 'public description',
             'gridPos': {'x': 0, 'y': 30, 'w': 24, 'h': 1}, 'panels': []},
            {'id': 2101, 'type': 'graph', 'title': 'public cache metric',
             'gridPos': {'x': 1, 'y': 31, 'w': 7, 'h': 6},
             'targets': [{'metric': 'navi_sched.cache.used_bytes', 'alias': 'public / $tag_host_ip',
                          'tags': {'role': 'cache_server', 'host_ip': '[[client_host]]'},
                          'filters': [{'tagk': 'host_ip', 'type': 'regexp',
                                       'filter': '^chosen$', 'groupBy': True}]}]},
            {'id': 2102, 'type': 'row', 'title': '缓存服务端',
             'description': 'not owned by cache', 'panels': []},
        ])
        original['templating']['list'].append({'name': 'cache_server_legacy',
            'query': 'existing public owner', 'current': {'value': 'chosen', 'text': 'Chosen'},
            'options': [{'value': 'chosen', 'selected': True}]})
        before = copy.deepcopy(original)
        generated = module.extend_dashboard(original)
        def public_projection(model):
            result = copy.deepcopy(model)
            result['panels'] = [p for p in result['panels'] if p.get('description') != 'navi_sched_cache']
            return result
        self.assertEqual(before, original)
        self.assertEqual(before, public_projection(generated))
        for transform in (module.configure_cache_observability, module.configure_cache_filters,
                          module.standardize_dashboard, module.repair_cache_query_grouping):
            with self.subTest(entrypoint=transform.__name__):
                source = copy.deepcopy(generated)
                expected = copy.deepcopy(source)
                actual = transform(source)
                self.assertEqual(expected, source)
                self.assertEqual(before, public_projection(actual))

    def test_cli_add_and_update_do_not_rewrite_public_objects(self):
        original = dashboard()
        original['links'] = [{'url': '?${master_pod_ip:queryparam}&var-host=*'}]
        for variable in original['templating']['list']:
            variable['allValue'] = 'None'
            variable['current'] = {'value': 'user-'+variable['name'], 'text': 'User choice'}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            source, target = path/'input.json', path/'output.json'
            for repeat in range(2):
                source.write_text(json.dumps(original if repeat == 0 else result))
                completed = subprocess.run([sys.executable, str(Path(module.__file__)),
                                            '--input', str(source), '--output', str(target)],
                                           capture_output=True, text=True)
                self.assertEqual(0, completed.returncode, completed.stderr)
                result = json.loads(target.read_text())
                public = copy.deepcopy(result)
                public['panels'] = [p for p in public['panels'] if p.get('description') != 'navi_sched_cache']
                self.assertEqual(original, public)
                self.assertEqual(2, len(list(module.owned_cache_rows(result))))

    def test_unmanaged_panels_inside_cache_rows_are_preserved(self):
        generated = module.extend_dashboard(dashboard())
        row = next(module.owned_cache_rows(generated))
        public = {'id': 7000, 'title': 'Chunk 写入 QPS', 'type': 'graph',
                  'gridPos': {'x': 7, 'y': 999, 'w': 5, 'h': 4},
                  'targets': [{'metric': 'public.cpu', 'alias': 'user alias',
                               'tags': {'host_ip': '[[client_host]]'}}]}
        mixed = {'id': 7001, 'title': 'user mixed view', 'type': 'graph',
                 'targets': [{'metric': 'navi_sched.cache.used_bytes', 'alias': 'owned by user'},
                             {'metric': 'public.cpu', 'alias': 'public half'}]}
        row['panels'].extend([copy.deepcopy(public), copy.deepcopy(mixed)])
        updated = module.configure_cache_filters(generated)
        for expected in (public, mixed):
            matches = [p for r in module.owned_cache_rows(updated) for p in r['panels'] if p['id'] == expected['id']]
            self.assertEqual([expected], matches)

    def test_ambiguous_empty_owned_row_fails_without_touching_input(self):
        original = dashboard()
        original['panels'].append({'id': 901, 'title': '缓存服务端', 'type': 'row',
                                   'description': 'navi_sched_cache', 'collapsed': False,
                                   'gridPos': {'y': 20}, 'panels': []})
        before = copy.deepcopy(original)
        with self.assertRaisesRegex(ValueError, 'explicit cache panels'):
            module.configure_cache_filters(original)
        self.assertEqual(before, original)

    def test_cache_requires_only_the_existing_single_deployment_selector(self):
        original = dashboard()
        original['templating']['list'] = [v for v in original['templating']['list']
                                          if v['name'] not in ('master_deployment', 'client_deployment')]
        result = module.extend_dashboard(original)
        self.assertEqual(original['templating'], result['templating'])
        for row in module.owned_cache_rows(result):
            for panel in row['panels']:
                for target in panel.get('targets', []):
                    self.assertEqual('[[deployment]]', target['tags']['deployment_name'])
                self.assertNotIn('master_deployment', json.dumps(panel))
                self.assertNotIn('client_deployment', json.dumps(panel))

    def test_none_all_uses_existing_raw_selector_without_rewriting_the_variable(self):
        original = dashboard()
        for variable in original['templating']['list']:
            if variable['name'] in ('host', 'app'):
                variable['allValue'] = 'None'
                variable['current'] = {'text': 'All', 'value': 'None'}
        result = module.extend_dashboard(original)
        self.assertEqual(original['templating'], result['templating'])
        for row in module.owned_cache_rows(result):
            for panel in row['panels']:
                for target in panel.get('targets', []):
                    self.assertEqual('[[host]]', target['tags']['host_ip'])
                    self.assertEqual('[[app]]', target['tags']['hippo_app'])
                    host = next(f for f in target['filters'] if f['tagk']=='host_ip' and f['filter']!='*')
                    self.assertEqual('wildcard', host['type'])
                    self.assertEqual('[[host]]', host['filter'])
                    self.assertNotIn('${master_pod_ip:queryparam}', json.dumps(panel))
                    self.assertNotIn('${client_host:queryparam}', json.dumps(panel))

    def test_host_native_wildcard_contract_preserves_all_and_user_choices(self):
        for choice in ('None', '*', '33.1.2.3', ['33.1.2.3', '33.2.3.4'], '203.0.113.254'):
            with self.subTest(choice=choice):
                original = dashboard()
                host = next(v for v in original['templating']['list'] if v['name']=='host')
                host.update(allValue='None', current={'value': choice, 'text': choice})
                result = module.extend_dashboard(original)
                self.assertEqual(original['templating'], result['templating'])
                for panel in module.cache_panels(result):
                    for target in panel['targets']:
                        for name in ('host_ip', 'container_ip'):
                            self.assertEqual('[[host]]', target['tags'][name])
                            selector = next(f for f in target['filters']
                                            if f['tagk']==name and f['filter']!='*')
                            self.assertEqual('wildcard', selector['type'])
                            self.assertEqual('[[host]]', selector['filter'])
                        self.assertNotIn('^${host:regex}$', json.dumps(target))

    def test_rejects_other_dashboard(self):
        with self.assertRaisesRegex(ValueError, 'NaviSched'):
            module.extend_dashboard({'uid': 'other', 'panels': []})


if __name__ == '__main__':
    unittest.main(verbosity=2)

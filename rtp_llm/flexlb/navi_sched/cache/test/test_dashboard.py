import copy
import importlib.util
from pathlib import Path
import unittest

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
    def test_appends_cache_panels_without_new_variables_or_changed_scheduler_panels(self):
        original = dashboard()
        before = copy.deepcopy(original)
        result = module.extend_dashboard(original)
        self.assertEqual(before, original)
        self.assertEqual(before['panels'], result['panels'][:1])
        self.assertEqual(118, result['version'])
        self.assertEqual([v['name'] for v in before['templating']['list'] if v['name'] != 'client_host'],
                         [v['name'] for v in result['templating']['list']])
        self.assertEqual(['缓存服务端', '缓存客户端'], [p['title'] for p in result['panels'][1:]])
        ids = [p['id'] for row in result['panels'][1:] for p in [row, *row['panels']]]
        self.assertGreater(len(ids), 30)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertGreater(min(ids), 900)
        with self.assertRaisesRegex(ValueError, 'already exist'):
            module.extend_dashboard(result)

    def test_removes_legacy_cache_variables_and_reuses_shared_selectors(self):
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
        self.assertEqual(118, result['version'])
        variables = {v['name']: v for v in result['templating']['list']}
        self.assertEqual({v['name'] for v in original['templating']['list'] if v['name'] != 'client_host'}, set(variables))
        for variable in original['templating']['list']:
            name = variable['name']
            if name == 'client_host':
                continue
            for field in ('current', 'options', 'multi', 'includeAll'):
                if name == 'app' and field == 'multi':
                    self.assertTrue(variables[name][field])
                elif name == 'app' and field == 'current':
                    self.assertEqual([variable[field]['value']], variables[name][field]['value'])
                else:
                    self.assertEqual(variable[field], variables[name][field])
            if name in ('deployment', 'bucket', 'residual_bucket'):
                self.assertEqual(variable, variables[name])
        for name in ('master_deployment', 'client_deployment', 'host'):
            self.assertIn('navi_sched.role.alive', variables[name]['query'])
            self.assertIn('hippo_app=[[app]]', variables[name]['query'])
            self.assertNotIn('role=', variables[name]['query'])
        self.assertNotIn('deployment_name=[[deployment]]', variables['host']['query'])
        for row in result['panels'][1:]:
            for panel in row['panels']:
                for target in panel['targets']:
                    tags = target['tags']
                    server = tags['role'] == 'cache_server'
                    self.assertEqual('[[app]]', tags['hippo_app'])
                    self.assertEqual('[[master_deployment]]' if server else '[[client_deployment]]', tags['deployment_name'])
                    self.assertEqual('[[host]]', tags['host_ip'])
                    self.assertEqual('[[master_pod_role]]', tags['hippo_role'])
                    self.assertEqual('[[master_pod_ip]]', tags['container_ip'])
                    self.assertNotIn('physical_host_ip', tags)
                    self.assertNotIn('filters', target)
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
                    self.assertIn('$tag_host_ip', target['alias'])
                    self.assertIn('$tag_container_ip', target['alias'])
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
        self.assertTrue(variables['app']['multi'])
        self.assertEqual('*', variables['master_pod_role']['allValue'])
        self.assertEqual('*', variables['host']['allValue'])

    def test_delete_requests_include_absent_keys_and_failures(self):
        result = module.extend_dashboard(dashboard())
        panels = {panel['title']: panel for row in result['panels'] if row.get('description') == 'navi_sched_cache'
                  for panel in row['panels']}
        for name in ('回收 Key 请求 QPS', '回收 Key 端到端延迟', '删除 Key 请求 QPS', '删除 Key 服务端处理延迟'):
            with self.subTest(panel=name):
                target, = panels[name]['targets']
                self.assertEqual('3', target['tags']['operation'])
                self.assertNotIn('status', target['tags'])
                self.assertNotIn('filters', target)
                self.assertEqual({'operation': '3'}, target['cache_fixed_tags'])

    def test_rejects_missing_shared_selectors_instead_of_creating_more(self):
        original = dashboard()
        original['templating']['list'] = [v for v in original['templating']['list'] if v['name'] != 'host']
        with self.assertRaisesRegex(ValueError, 'missing shared NaviSched selectors: host'):
            module.extend_dashboard(original)

    def test_replaces_client_host_references_in_non_cache_panels_and_queries(self):
        original = dashboard()
        original['panels'][0]['panels'][0]['targets'][0]['tags']['host_ip'] = '[[client_host]]'
        original['links'] = [{'url': '?var-host=${client_host}&x=$client_host'}]
        result = module.extend_dashboard(original)
        self.assertEqual('[[host]]', result['panels'][0]['panels'][0]['targets'][0]['tags']['host_ip'])
        self.assertEqual('?var-host=${host}&x=$host', result['links'][0]['url'])
        self.assertNotIn('client_host', str(result))

    def test_standardization_keeps_network_in_resources_and_expands_host_by_default(self):
        original = module.extend_dashboard(dashboard())
        original['panels'].insert(0, {
            'id': 901, 'title': 'Master - 容器资源与健康', 'type': 'row',
            'gridPos': {'x': 0, 'y': 0, 'w': 24, 'h': 1}, 'panels': []})
        original['panels'].extend([
            {'id': 902, 'title': 'Master - 容器网络', 'type': 'row', 'panels': []},
            {'id': 903, 'title': 'Master 网络收发带宽', 'type': 'graph',
             'targets': [{'metric': 'pod.network', 'tenant': 'asi', 'alias': '接收',
                          'tags': {'hippo_app': '[[app]]', 'hippo_role': '[[master_pod_role]]',
                                   'ip': '[[master_pod_ip]]'}}]},
        ])
        before = copy.deepcopy(original)
        result = module.standardize_dashboard(original)
        self.assertEqual(before, original)
        resources = result['panels'][0]
        self.assertEqual(['Master 网络收发带宽'], [p['title'] for p in resources['panels']])
        self.assertFalse(any(p['title'] == 'Master - 容器网络' for p in result['panels']))
        target, = resources['panels'][0]['targets']
        self.assertIn('$tag_ip', target['alias'])
        self.assertIn('没有 host_ip 标签', resources['description'])
        self.assertNotIn('host_ip', target['tags'])
        variables = {v['name']: v for v in result['templating']['list']}
        self.assertEqual('*', variables['host']['allValue'])
        self.assertEqual(result, module.standardize_dashboard(result))

    def test_rejects_other_dashboard(self):
        with self.assertRaisesRegex(ValueError, 'NaviSched'):
            module.extend_dashboard({'uid': 'other', 'panels': []})


if __name__ == '__main__':
    unittest.main(verbosity=2)

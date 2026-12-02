import copy
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('cache_dashboard', Path(__file__).parents[1]/'packaging/extend_dashboard.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class DashboardTest(unittest.TestCase):
    def test_preserves_existing_nested_panels_and_allocates_unique_ids(self):
        original = {'uid': 'navi-sched-online', 'version': 87,
            'panels': [{'id': 2, 'title': 'existing', 'type': 'row',
                'gridPos': {'y': 10, 'h': 1}, 'panels': [{'id': 900, 'title': 'custom query',
                    'targets': [{'metric': 'unchanged'}]}]}],
            'templating': {'list': [{'name': 'app', 'current': {'value': 'existing_app'}}]}}
        before = copy.deepcopy(original)
        result = module.extend_dashboard(original)
        self.assertEqual(before, original)
        self.assertEqual(before['panels'], result['panels'][:1])
        self.assertEqual(87, result['version'])
        self.assertEqual(before['templating']['list'], result['templating']['list'][:1])
        self.assertEqual(['缓存服务端', '缓存客户端'], [p['title'] for p in result['panels'][1:]])
        ids = [p['id'] for row in result['panels'][1:] for p in [row, *row['panels']]]
        self.assertEqual(11, len(ids))
        self.assertEqual(11, len(set(ids)))
        self.assertGreater(min(ids), 900)
        for row, role in zip(result['panels'][1:], ('cache_server', 'cache_client')):
            for panel in row['panels']:
                for target in panel['targets']:
                    self.assertEqual(role, target['tags']['role'])
                    self.assertTrue(target['metric'].startswith('navi_sched.cache.'))
        with self.assertRaisesRegex(ValueError, 'already exist'):
            module.extend_dashboard(result)

    def test_existing_dashboard_filter_upgrade_preserves_unrelated_content(self):
        original = {'uid': 'navi-sched-online', 'version': 117,
                    'panels': [{'id': 1, 'title': 'scheduler', 'targets': [{'metric': 'original'}]}],
                    'templating': {'list': [{'name': 'app', 'query': 'original',
                                             'current': {'value': 'selected-app'}}]}}
        old = module.extend_dashboard(original)
        # Reproduce the published dashboard: cache App was separate and host absent.
        for row in old['panels'][1:]:
            for panel in row['panels']:
                for t in panel['targets']:
                    role = t['tags']['role']
                    t['tags'] = {'role': role, 'hippo_app': '[['+role+'_hippo_app]]'}
        old['templating']['list'].append({'name': 'cache_server_hippo_app'})
        before = copy.deepcopy(old)
        result = module.configure_cache_filters(old)
        self.assertEqual(before, old)
        self.assertEqual(original['panels'][0], result['panels'][0])
        self.assertEqual(original['templating']['list'][0], result['templating']['list'][0])
        self.assertEqual(117, result['version'])
        variables = {v['name']: v for v in result['templating']['list']}
        self.assertNotIn('cache_server_hippo_app', variables)
        for role in ('cache_server', 'cache_client'):
            for tag in ('deployment_name', 'host_ip', 'hippo_role', 'container_ip',
                        'physical_host_ip', 'operation', 'status'):
                variable = variables[role+'_'+tag]
                self.assertIn('hippo_app=[[app]]', variable['query'])
                self.assertIn('role='+role, variable['query'])
                if tag != 'deployment_name':
                    self.assertIn('deployment_name=[['+role+'_deployment_name]]', variable['query'])
                self.assertTrue(variable['includeAll'])
                self.assertEqual(tag != 'deployment_name', variable['multi'])
        for row in result['panels'][1:]:
            for panel in row['panels']:
                for target in panel['targets']:
                    tags = target['tags']
                    role = tags['role']
                    self.assertEqual('[[app]]', tags['hippo_app'])
                    for tag in ('deployment_name', 'host_ip', 'hippo_role', 'container_ip', 'physical_host_ip'):
                        self.assertEqual('[['+role+'_'+tag+']]', tags[tag])
                    if target['metric'].endswith(('budget_bytes', 'remaining_bytes')):
                        self.assertNotIn('operation', tags)
                        self.assertNotIn('status', tags)
                    else:
                        self.assertEqual('[['+role+'_operation]]', tags['operation'])
                        self.assertEqual('[['+role+'_status]]', tags['status'])
                    self.assertIn('$tag_hippo_app / $tag_deployment_name / $tag_host_ip', target['alias'])
        self.assertEqual(result, module.configure_cache_filters(result))

    def test_rejects_other_dashboard(self):
        with self.assertRaisesRegex(ValueError, 'NaviSched'):
            module.extend_dashboard({'uid': 'other', 'panels': []})


if __name__ == '__main__':
    unittest.main(verbosity=2)

import copy
import importlib.util
from pathlib import Path
import unittest

p = Path(__file__).parents[1] / 'scripts/monitoring_dashboard.py'
spec = importlib.util.spec_from_file_location('monitoring_dashboard', p)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class MonitoringGroupingTest(unittest.TestCase):
    def fixture(self):
        return {'templating': {'list': [{'name': name, 'includeAll': True, 'allValue': value}
                                       for name, value in [('app', 'None'), ('deployment', 'None'),
                                                           ('bucket', 'None'), ('host', '.*')]]},
                'panels': [{'id': 1, 'panels': [{'id': 2, 'targets': [{
                    'metric': 'example.latency', 'alias': 'latency / $tag_app / $tag_host / $tag_bucket',
                    'tags': {'app': '[[app]]', 'deployment': '[[deployment]]'},
                    'filters': [{'tagk': tag, 'type': kind, 'filter': value, 'groupBy': True}
                                for tag, kind, value in [('app', 'wildcard', '[[app]]'),
                                                         ('deployment', 'wildcard', '[[deployment]]'),
                                                         ('bucket', 'wildcard', '${bucket:pipe}'),
                                                         ('host', 'regexp', '^${host:regex}$')]]}]}]}]}

    def test_selectors_keep_filter_values_but_stop_grouping_and_naming_dimensions(self):
        before = self.fixture()
        original = copy.deepcopy(before)
        repaired = module.aggregate_selected_scope(before)
        self.assertEqual(before, original)
        source = original['panels'][0]['panels'][0]['targets'][0]
        target = repaired['panels'][0]['panels'][0]['targets'][0]
        anchors = [f for f in target['filters'] if f['filter'] == '*']
        self.assertEqual([], anchors)
        for original_filter, actual in zip(source['filters'], target['filters']):
            self.assertEqual(original_filter['filter'], actual['filter'])
            self.assertEqual(original_filter['type'], actual['type'])
            self.assertFalse(actual['groupBy'])
        self.assertEqual('latency', target['alias'])
        for key in set(source) - {'filters', 'alias'}:
            self.assertEqual(source[key], target[key])
        self.assertEqual(repaired, module.aggregate_selected_scope(repaired))

    def test_business_groups_and_aggregation_survive_selector_repair(self):
        value = self.fixture()
        target = value['panels'][0]['panels'][0]['targets'][0]
        target['alias'] = 'latency / $tag_status / $tag_host'
        target['aggregator'] = 'global_avg'
        business = dict(tagk='status', type='wildcard', filter='*', groupBy=True)
        target['filters'].append(business)
        repaired = module.aggregate_selected_scope(value)['panels'][0]['panels'][0]['targets'][0]
        self.assertEqual('latency / $tag_status', repaired['alias'])
        self.assertEqual(business, repaired['filters'][-1])
        self.assertEqual('global_avg', repaired['aggregator'])

    def test_redundant_anchor_and_grouping_override_cannot_restore_selector_groups(self):
        value = self.fixture()
        target = value['panels'][0]['panels'][0]['targets'][0]
        target['filters'].insert(0, dict(tagk='app', type='wildcard', filter='*', groupBy=True))
        target['filters'][1]['groupByVariable'] = 'true'
        value['templating']['list'][2]['allValue'] = '*'
        repaired = module.aggregate_selected_scope(value)
        filters = repaired['panels'][0]['panels'][0]['targets'][0]['filters']
        self.assertEqual(4, len(filters))
        self.assertTrue(all(not f['groupBy'] and 'groupByVariable' not in f for f in filters))
        self.assertEqual(value['templating'], repaired['templating'])

    def test_nested_rows_and_tables_have_legends_for_aggregated_results(self):
        value = self.fixture()
        table = value['panels'][0]['panels'][0]
        table.update(type='table-old', title='活跃主机')
        table['targets'][0]['metric'] = 'navi_sched.role.alive'
        table['targets'][0]['aggregator'] = 'max'
        table['targets'][0]['alias'] = '$tag_host'
        repaired = module.aggregate_selected_scope(value)
        table = repaired['panels'][0]['panels'][0]
        self.assertEqual('所选范围心跳实例数', table['title'])
        self.assertEqual('心跳实例数', table['targets'][0]['alias'])
        self.assertEqual('sum', table['targets'][0]['aggregator'])
        self.assertTrue(all(not style.get('link') and style.get('type') != 'hidden'
                            for style in table['styles']))
        self.assertEqual(repaired, module.aggregate_selected_scope(repaired))


    def test_enumerated_app_scope_keeps_query_and_choices_but_uses_empty_safe_regex(self):
        value = self.fixture()
        app = value['templating']['list'][0]
        app.update(query='suggest_tagv(navi_sched.role.alive,hippo_app)(1h-ago)(default)', options=[],
                   current={'value': ['chosen-app']})
        target = value['panels'][0]['panels'][0]['targets'][0]
        target['tags']['hippo_app'] = target['tags'].pop('app')
        target['filters'][0]['tagk'] = 'hippo_app'
        before = copy.deepcopy(value)
        repaired = module.configure_enumerated_app_scope(value)
        self.assertEqual(value, before)
        current = repaired['templating']['list'][0]
        self.assertIsNone(current['allValue'])
        for field in ('query', 'options', 'current'):
            self.assertEqual(app[field], current[field])
        result = repaired['panels'][0]['panels'][0]['targets'][0]
        self.assertEqual('regexp(^${app:regex}$)', result['tags']['hippo_app'])
        self.assertEqual('regexp', result['filters'][0]['type'])
        self.assertEqual('^${app:regex}$', result['filters'][0]['filter'])
        self.assertEqual(before['panels'][0]['panels'][0]['targets'][0]['filters'][1:], result['filters'][1:])
        self.assertEqual(repaired, module.configure_enumerated_app_scope(repaired))

    def test_enumerated_scope_rejects_unverified_source_or_missing_explicit_filter(self):
        value = self.fixture()
        value['templating']['list'][0]['query'] = 'unbounded-app-source'
        with self.assertRaises(ValueError):
            module.configure_enumerated_app_scope(value)
        value['templating']['list'][0]['query'] = 'suggest_tagv(navi_sched.role.alive,hippo_app)(1h-ago)(default)'
        target = value['panels'][0]['panels'][0]['targets'][0]
        target['tags']['hippo_app'] = '[[app]]'
        with self.assertRaises(ValueError):
            module.configure_enumerated_app_scope(value)

    def test_role_binding_is_explicit_and_preserves_business_role_and_aggregation(self):
        value = self.fixture()
        value['templating']['list'].append({'name': 'master_pod_role', 'allValue': '*'})
        target = value['panels'][0]['panels'][0]['targets'][0]
        target['aggregator'] = 'global_avg'
        target['filters'].append(dict(tagk='role', type='literal_or', filter='agent', groupBy=True))
        before = copy.deepcopy(value)
        self.assertEqual(value, module.bind_verified_container_roles(value, set()))
        repaired = module.bind_verified_container_roles(value, {(2, 0)})
        self.assertEqual(before, value)
        actual = repaired['panels'][0]['panels'][0]['targets'][0]
        self.assertEqual('global_avg', actual['aggregator'])
        self.assertEqual(target['filters'], actual['filters'][:-1])
        self.assertEqual('hippo_role', actual['filters'][-1]['tagk'])
        self.assertFalse(actual['filters'][-1]['groupBy'])
        self.assertEqual('[[master_pod_role]]', actual['tags']['hippo_role'])
        self.assertEqual(repaired, module.bind_verified_container_roles(repaired, {(2, 0)}))

    def test_role_binding_rejects_missing_selector_target_or_conflicting_filter(self):
        value = self.fixture()
        with self.assertRaises(ValueError):
            module.bind_verified_container_roles(value, {(2, 0)})
        value['templating']['list'].append({'name': 'master_pod_role'})
        with self.assertRaises(ValueError):
            module.bind_verified_container_roles(value, {(999, 0)})
        value['panels'][0]['panels'][0]['targets'][0]['filters'].append(
            dict(tagk='hippo_role', type='literal_or', filter='fixed-role', groupBy=True))
        with self.assertRaises(ValueError):
            module.bind_verified_container_roles(value, {(2, 0)})


if __name__ == '__main__':
    unittest.main()

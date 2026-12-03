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

    def test_only_named_optional_dimensions_get_anchors_and_selectors_survive(self):
        before = self.fixture()
        original = copy.deepcopy(before)
        repaired = module.repair_optional_selector_grouping(before)
        self.assertEqual(before, original)
        source = original['panels'][0]['panels'][0]['targets'][0]
        target = repaired['panels'][0]['panels'][0]['targets'][0]
        anchors = [f for f in target['filters'] if f['filter'] == '*']
        self.assertEqual({'app', 'bucket'}, {f['tagk'] for f in anchors})
        self.assertEqual(source['filters'], target['filters'][len(anchors):])
        for key in set(source) - {'filters'}:
            self.assertEqual(source[key], target[key])
        self.assertEqual(repaired, module.repair_optional_selector_grouping(repaired))

    def test_aggregated_or_unnamed_dimension_is_not_forced_into_grouping(self):
        value = self.fixture()
        target = value['panels'][0]['panels'][0]['targets'][0]
        target['alias'] = 'latency / $tag_host'
        self.assertEqual(value, module.repair_optional_selector_grouping(value))

    def test_existing_fixed_grouping_and_non_sentinel_all_values_are_preserved(self):
        value = self.fixture()
        target = value['panels'][0]['panels'][0]['targets'][0]
        target['filters'].insert(0, dict(tagk='app', type='wildcard', filter='*', groupBy=True))
        value['templating']['list'][2]['allValue'] = '*'
        self.assertEqual(value, module.repair_optional_selector_grouping(value))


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


if __name__ == '__main__':
    unittest.main()

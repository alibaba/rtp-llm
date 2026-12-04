import copy
import io
import unittest
from urllib.error import HTTPError
import importlib.util
from pathlib import Path

path = Path(__file__).parents[1] / 'scripts/monitoring_query_batch.py'
spec = importlib.util.spec_from_file_location('monitoring_query_batch', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
BatchRunner = module.BatchRunner
BatchResponseError = module.BatchResponseError
group_cases = module.group_cases
route_series = module.route_series


def case(name, value='*', tenant='default', limit='avg:top:100'):
    return {'name': name, 'tenant': tenant, 'body': {'start': 1000, 'end': 2000,
        'limit': limit, 'queries': [{'metric': 'same.metric', 'aggregator': 'sum',
        'filters': [{'tagk': 'host_ip', 'filter': value, 'type': 'wildcard', 'groupBy': False}]}]}}


class BatchQueryTest(unittest.TestCase):
    def test_same_metric_routes_by_id_and_preserves_empty_negative_case(self):
        cases = [case('all'), case('missing', 'absent'), case('single', 'node-a')]
        data = [{'id': 2, 'metric': 'same.metric', 'tags': {}, 'dps': {'1': 3}},
                {'id': 0, 'metric': 'same.metric', 'tags': {}, 'dps': {'1': 7}}]
        routed = route_series(cases, data)
        self.assertEqual(7, routed[0][0]['dps']['1'])
        self.assertEqual([], routed[1])
        self.assertEqual(3, routed[2][0]['dps']['1'])

    def test_different_tenant_window_or_limit_cannot_share_request(self):
        cases = [case('a'), case('b'), case('asi', tenant='asi'), case('other_limit', limit='avg:top:1000')]
        later = case('other_window');later['body']['end'] = 3000;cases.append(later)
        self.assertEqual([1, 1, 1, 2], sorted(map(len, group_cases(cases, 8))))

    def test_507_splits_without_rewriting_filters_windows_or_limits(self):
        cases = [case('a'), case('b', 'node-a'), case('c', 'absent')]
        before = copy.deepcopy(cases)
        requests = []
        def transport(tenant, body, timeout):
            requests.append(copy.deepcopy(body))
            if len(body['queries']) > 1:
                raise HTTPError('https://example.invalid', 507, 'batch too large', {}, None)
            query = body['queries'][0]
            data = [] if query['filters'][0]['filter'] == 'absent' else [
                {'id': 0, 'metric': query['metric'], 'dps': {'1': 1}}]
            return 200, data
        runner = BatchRunner(transport, io.StringIO())
        runner.total = len(cases)
        results = runner.run(cases)
        self.assertEqual(cases, before)
        self.assertEqual(2, runner.splits)
        self.assertEqual([200, 200, 200], [r['http'] for r in results])
        self.assertEqual([], results[2]['data'])
        self.assertTrue(all(r['start'] == 1000 and r['end'] == 2000 and r['limit'] == 'avg:top:100' for r in requests))

    def test_authentication_error_does_not_fan_out_or_look_like_empty_success(self):
        def transport(*args):
            raise HTTPError('https://example.invalid', 403, 'denied', {}, None)
        runner = BatchRunner(transport, None)
        results = runner.run([case('a'), case('b')])
        self.assertEqual(1, runner.requests)
        self.assertTrue(all(r['http'] == 403 and 'data' not in r for r in results))

    def test_malformed_query_ids_or_metric_mismatch_are_rejected(self):
        for data in [[{'metric': 'same.metric', 'dps': {}}],
                     [{'id': 1, 'metric': 'same.metric', 'dps': {}}],
                     [{'id': 0, 'metric': 'other.metric', 'dps': {}}]]:
            with self.assertRaises(BatchResponseError):
                route_series([case('a')], data)


if __name__ == '__main__':
    unittest.main()


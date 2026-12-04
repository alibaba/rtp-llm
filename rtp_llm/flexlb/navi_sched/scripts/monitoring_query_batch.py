"""Batch KMonitor query cases through an injected transport, without application dependencies."""
import hashlib
import json
import threading
import time
from collections import defaultdict


class BatchResponseError(Exception):
    pass


def case_fingerprint(case):
    values = {'name': case['name'], 'tenant': case.get('tenant', 'default'), 'body': case['body']}
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def group_cases(cases, batch_size):
    groups = defaultdict(list)
    for case in cases:
        if len(case['body']['queries']) != 1:
            raise ValueError('Each case must contain exactly one target query')
        envelope = {key: value for key, value in case['body'].items() if key != 'queries'}
        key = (case.get('tenant', 'default'), json.dumps(envelope, sort_keys=True))
        groups[key].append(case)
    return [group[start:start + batch_size] for group in groups.values()
            for start in range(0, len(group), batch_size)]


def route_series(cases, data):
    if not isinstance(data, list):
        raise BatchResponseError('Backend did not return a series list')
    routed = [[] for _ in cases]
    for series in data:
        if not isinstance(series, dict) or 'dps' not in series:
            raise BatchResponseError('Backend returned an error instead of samples')
        index = series.get('id')
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(cases):
            raise BatchResponseError('Missing or invalid query ID')
        if series.get('metric') != cases[index]['body']['queries'][0]['metric']:
            raise BatchResponseError('Response metric does not match its query ID')
        routed[index].append(series)
    return routed


class BatchRunner:
    def __init__(self, transport, checkpoint, timeout=60):
        self.transport = transport
        self.checkpoint = checkpoint
        self.timeout = timeout
        self.lock = threading.Lock()
        self.requests = 0
        self.splits = 0
        self.completed = 0
        self.started = time.monotonic()
        self.last_progress = self.started
        self.total = 0

    def record(self, results):
        with self.lock:
            if self.checkpoint is not None:
                for result in results:
                    self.checkpoint.write(json.dumps(result, ensure_ascii=False) + '\n')
                self.checkpoint.flush()
            self.completed += len(results)
            now = time.monotonic()
            if now - self.last_progress >= 15 or self.completed == self.total:
                self.last_progress = now
                print(json.dumps({'completed': self.completed, 'total': self.total,
                                  'http_requests': self.requests, 'split_batches': self.splits,
                                  'elapsed_seconds': round(now - self.started, 1)}), flush=True)

    def run(self, cases):
        begin = time.monotonic()
        envelope = {key: value for key, value in cases[0]['body'].items() if key != 'queries'}
        body = {**envelope, 'queries': [case['body']['queries'][0] for case in cases]}
        with self.lock:
            self.requests += 1
        try:
            status, data = self.transport(cases[0].get('tenant', 'default'), body, self.timeout)
            if status != 200:
                raise BatchResponseError('Non-success HTTP status')
            routed = route_series(cases, data)
            results = [{**case, 'http': status, 'data': series,
                        'elapsed': time.monotonic() - begin, 'batch_size': len(cases),
                        'fingerprint': case_fingerprint(case)}
                       for case, series in zip(cases, routed)]
        except Exception as error:
            status = getattr(error, 'code', None)
            close = getattr(error, 'close', None)
            if callable(close):
                close()
            if len(cases) > 1 and status not in {301, 302, 303, 307, 308, 401, 403}:
                with self.lock:
                    self.splits += 1
                middle = len(cases) // 2
                return self.run(cases[:middle]) + self.run(cases[middle:])
            results = [{**case, 'http': status, 'error': type(error).__name__,
                        'elapsed': time.monotonic() - begin, 'batch_size': len(cases),
                        'fingerprint': case_fingerprint(case)} for case in cases]
        self.record(results)
        return results



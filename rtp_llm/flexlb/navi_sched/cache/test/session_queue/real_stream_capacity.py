"""Actual persistent Navi RPC sessions on one isolated physical server.

Run inside an existing native SDK environment. Loopback endpoint aliases are
logical channels, not distinct machines or Python business clients.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import tempfile
import time

os.environ['NAVI_SCHED_CACHE_KMON_ENABLE'] = '0'
from navi_sched.cache import _navi_sched_cache_core as core
from navi_sched.cache.config import NaviSchedCacheClientConfig, NaviSchedCacheServerConfig, runtime_config


def proc_stats(pid, port=None):
    base = Path('/proc') / str(pid)
    status = dict(line.split(':', 1) for line in (base / 'status').read_text().splitlines() if ':' in line)
    inodes = set()
    non_socket_types = {}
    fds = list((base / 'fd').iterdir())
    for fd in fds:
        try:
            target = fd.readlink().as_posix()
        except FileNotFoundError:
            continue
        match = re.fullmatch(r'socket:\[(\d+)\]', target)
        if match:
            inodes.add(match[1])
        else:
            kind = target if target.startswith(('anon_inode:', 'pipe:[')) else 'regular_or_other'
            if kind.startswith('pipe:'): kind = 'pipe'
            non_socket_types[kind] = non_socket_types.get(kind,0)+1
    established = 0
    states = {}
    for name in ('tcp', 'tcp6'):
        for line in (base / 'net' / name).read_text().splitlines()[1:]:
            fields = line.split()
            if fields[9] in inodes and (port is None or int(fields[1].rsplit(':', 1)[1], 16) == port):
                states[fields[3]] = states.get(fields[3], 0) + 1
                if fields[3] == '01':
                    established += 1
    socket_types = {}
    tcp_kernel_states = {}
    tcp_fd_states = {}
    if pid == os.getpid():
        libc = ctypes.CDLL(None, use_errno=True)
        for fd in fds:
            try:
                if not fd.readlink().as_posix().startswith('socket:['):
                    continue
            except FileNotFoundError:
                continue
            values = []
            for option in (39, 3, 38):  # Linux SO_DOMAIN, SO_TYPE, SO_PROTOCOL; existing FD only.
                value, length = ctypes.c_int(), ctypes.c_uint(ctypes.sizeof(ctypes.c_int))
                result = libc.getsockopt(int(fd.name), 1, option, ctypes.byref(value), ctypes.byref(length))
                values.append(value.value if result == 0 else -1)
            name = 'domain/type/protocol=' + '/'.join(map(str, values))
            socket_types[name] = socket_types.get(name, 0) + 1
            if values == [2, 1, 6]:
                info = ctypes.create_string_buffer(256); length = ctypes.c_uint(256)
                if libc.getsockopt(int(fd.name), 6, 11, info, ctypes.byref(length)) == 0:
                    state = str(info.raw[0]); tcp_kernel_states[state] = tcp_kernel_states.get(state, 0) + 1
                    tcp_fd_states[str(fd.name)] = int(state)
    unix_inodes = set()
    for line in (base / 'net' / 'unix').read_text().splitlines()[1:]:
        fields = line.split()
        if len(fields) > 6 and fields[6] in inodes:
            unix_inodes.add(fields[6])
    return {'pid': pid, 'rss_kib': int(status['VmRSS'].split()[0]),
            'threads': int(status['Threads']), 'fds': len(fds),
            'owned_established_tcp_sockets': established,
            'socket_fds': len(inodes), 'non_socket_fd_types': non_socket_types, 'unix_socket_fds': len(unix_inodes), 'socket_fd_kernel_types': socket_types, 'tcp_info_state_counts': tcp_kernel_states, 'tcp_info_fd_states': tcp_fd_states, 'owned_tcp_states': states,
            'nofile_soft': resource.getrlimit(resource.RLIMIT_NOFILE)[0]}


def with_logging(value, name):
    config = json.loads(value)
    config['log_config'] = {'file_appenders': [{'file_name': str(Path.cwd() / (name + '.schedule.log')),
        'log_level': 'SCHEDULE2', 'flush': True, 'max_file_size': 512, 'compress': False,
        'log_keep_count': 2}]}
    return json.dumps(config)


def server_main(capacity):
    runtime = core._Runtime()
    config = NaviSchedCacheServerConfig(processing_size=capacity, queue_size=1024 if capacity == 1024 else 8192,
                                        execution_reserve_bytes=64 * 1024 * 1024)
    runtime.start('isolated_session_server', config.server_biz,
                  with_logging(runtime_config(config, server=True, container_bytes=256 * 1024 * 1024), 'server'), 0)
    print('READY=' + json.dumps({'port': runtime.port, 'pid': os.getpid()}), flush=True)
    try:
        for command in sys.stdin:
            if command.strip() == 'stats':
                print('STATS=' + json.dumps(proc_stats(os.getpid(), runtime.port)), flush=True)
            elif command.strip() == 'stop':
                break
    finally:
        runtime.close()


def read_tag(process, tag):
    for line in process.stdout:
        if line.startswith(tag + '='):
            return json.loads(line.split('=', 1)[1])
    raise RuntimeError('Isolated child exited before ' + tag)


def queue_observation():
    paths = sorted(Path.cwd().glob('server.schedule.log*'), key=lambda p: p.stat().st_mtime_ns)
    counts, capped, decrements, line_count = [], [], 0, 0
    for path in paths:
        with path.open(errors='replace') as log:
            for line in log:
                line_count += 1
                match = re.search(r'inc processing count, queue size\[(\d+)\] processing count\[(\d+)\]', line)
                if match:
                    counts.append({'queue': int(match[1]), 'processing': int(match[2])})
                if 'dec processing count, queue size[' in line:
                    decrements += 1
                match = re.search(r'processing count\[(\d+)\] exceed, skip, schedule queue size\[(\d+)\]', line)
                if match:
                    capped.append({'processing': int(match[1]), 'queue': int(match[2])})
    return {'source': 'Actual server Navi TaskQueue SCHEDULE logs, not mocked counters',
            'log_bytes': sum(path.stat().st_size for path in paths), 'log_lines': line_count,
            'inc_records': len(counts), 'dec_records': decrements,
            'inc_minus_dec_log_records_not_instant_count': len(counts) - decrements,
            'counter_scope': 'Scheduler log count samples; logger startup/shutdown does not form a complete increment journal.',
            'last_logged_inc': counts[-1] if counts else None,
            'max_logged_processing': max((x['processing'] for x in counts), default=None),
            'max_logged_queue': max((x['queue'] for x in counts), default=None),
            'last_cap_skip': capped[-1] if capped else None}


def request(action, index, generation=''):
    value = core._Operation()
    value.action = action
    value.key_hash = hashlib.sha256(('real-session-' + str(index)).encode()).hexdigest()
    value.generation = generation
    value.record_id = 'dispatch-' + str(index)
    return value


def close_wave(client, process, port, count, baseline, require_fd_baseline=False):
    report = {'server_before': baseline}
    close_started = time.monotonic()
    close_deadline = close_started + 30
    client.close()
    client = None
    for _ in range(100):
        process.stdin.write('stats\n'); process.stdin.flush()
        released = read_tag(process, 'STATS')
        if released['owned_established_tcp_sockets'] == 0:
            break
        time.sleep(0.05)
    assert released['owned_established_tcp_sockets'] == 0
    report['server_after_client_close'] = released
    report['client_after_close'] = proc_stats(os.getpid())
    # TCP close precedes asynchronous graph destruction. Require a fresh
    # diagnostic admission after the original graph holders have drained.
    probes = []
    for attempt in range(5):
        assert time.monotonic() < close_deadline, 'Graph close exceeded fixed30s bound'
        diagnostic = core._Runtime()
        diagnostic_config = NaviSchedCacheClientConfig(diagnostic_nodes=[('127.0.0.1', port)], replicas=1)
        diagnostic.start('isolated_release_diagnostic', 'navi_sched.cache.client', runtime_config(diagnostic_config), 0)
        try:
            node = core._Node(); node.host, node.port, node.biz = '127.0.0.1', port, 'navi_sched.cache.server'
            sent = request(core._Action.LIST, count + 1)
            replies = diagnostic.call([node], [sent], max(1, min(15000, int((close_deadline - time.monotonic()) * 1000))))
            assert replies[0] is not None and replies[0].status == 0 and replies[0].key_hash == sent.key_hash
            observation = queue_observation()
            sample = observation['last_logged_inc']
            probes.append(sample)
        finally:
            diagnostic.close()
        if sample == {'queue': 0, 'processing': 2}:
            break
        time.sleep(0.1)
    assert probes[-1] == {'queue': 0, 'processing': 2}
    report['release_diagnostic'] = {'max_additional_live_streams': 1, 'reply_verified': True,
        'native_counter_samples': probes, 'convergence_seconds': time.monotonic() - close_started,
        'scope': 'Final processing2 = maintenance1 + diagnostic1; no original session remains'}
    for _ in range(100):
        process.stdin.write('stats\n'); process.stdin.flush()
        released = read_tag(process, 'STATS')
        if released['owned_established_tcp_sockets'] == 0:
            break
        time.sleep(0.05)
    report['server_immediate_after_diagnostic_close'] = released
    socket_samples = []
    while time.monotonic() < close_deadline:
        process.stdin.write('stats\n'); process.stdin.flush()
        released = read_tag(process, 'STATS')
        socket_samples.append({'elapsed_seconds': time.monotonic() - close_started,
            'fds': released['fds'], 'socket_fds': released['socket_fds'],
            'owned_tcp_states': released['owned_tcp_states'], 'unix_socket_fds': released['unix_socket_fds']})
        at_baseline = released['owned_tcp_states'] == baseline['owned_tcp_states']
        if require_fd_baseline:
            at_baseline = at_baseline and released['socket_fds'] == baseline['socket_fds'] and released['tcp_info_state_counts'] == baseline['tcp_info_state_counts']
        if at_baseline:
            break
        time.sleep(0.1)
    report['server_after_bounded_socket_release'] = released
    report['socket_release_samples'] = socket_samples
    report['close_elapsed_seconds'] = time.monotonic() - close_started
    report['close_bound_seconds'] = 30
    Path('close-wave-observation.json').write_text(json.dumps(report, indent=2)+'\n')
    assert report['close_elapsed_seconds'] <= 30, 'Close exceeded fixed30s bound'
    assert released['owned_established_tcp_sockets'] == 0
    assert released['owned_tcp_states'] == report['server_before']['owned_tcp_states'], 'TCP transports did not return to baseline within30s'
    report['retained_auxiliary_socket_fds'] = released['socket_fds'] - report['server_before']['socket_fds']
    report['fd_scope'] = 'Existing socket FDs measured directly; retained TCP_CLOSE descriptors are not called a bounded pool.'
    if require_fd_baseline:
        report['total_fd_delta_from_single_stream_warmup'] = released['fds']-baseline['fds']
        report['non_socket_fd_scope'] = 'Measured separately: total FD is not claimed reclaimed when lazy eventpoll/eventfd initialization remains.'
        assert released['socket_fds'] == baseline['socket_fds'], 'Socket FDs did not return to warm baseline within30s'
        assert released['tcp_info_state_counts'] == baseline['tcp_info_state_counts'], 'Kernel TCP FD states differ from warm baseline'
        report['strict_warm_socket_fd_baseline_verified'] = True

    return report


def exercise(count, capacity, batch, waves=1, session_only=False, observe_idle=0, require_fd_baseline=False):
    limit, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if limit < 8192:
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(8192, hard), hard))
    child_log = open('server-stdio.log', 'w')
    Path('server-stdio.log').chmod(0o600)
    process = subprocess.Popen([sys.executable, __file__, '--server', '--capacity', str(capacity)],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=child_log, text=True)
    client = None
    report = {'native_module_sha256': hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest(), 'requested_sessions': count, 'server_processing': capacity, 'server_queue_size': 1024 if capacity == 1024 else 8192,
              'client_processing_test_override': 8192, 'native_thread_num_per_queue': 4,
              'server_processes': 1, 'client_processes': 1, 'new_application_threads': 0,
              'scope': 'Real long Navi RPC sessions via distinct127/8aliases; not1500business workers/GIG physical cluster E2E.'}
    try:
        ready = read_tag(process, 'READY')
        port = ready['port']
        nodes = []
        endpoints = []
        for index in range(count):
            host = '127.1.' + str(index // 254) + '.' + str(index % 254 + 1)
            node = core._Node(); node.host, node.port, node.biz = host, port, 'navi_sched.cache.server'
            nodes.append(node); endpoints.append((host, port))
        client_config = NaviSchedCacheClientConfig(diagnostic_nodes=endpoints, replicas=1)
        value = json.loads(runtime_config(client_config))
        value['engine_config']['builtin_task_queue']['processing_size'] = 8192
        value['engine_config']['builtin_task_queue']['queue_size'] = 8192
        client = core._Runtime()
        report['client_before'] = proc_stats(os.getpid())
        process.stdin.write('stats\n'); process.stdin.flush(); report['server_before'] = read_tag(process, 'STATS')
        if require_fd_baseline:
            # Exactly one small stream warms the standard gRPC pollers. This is
            # not a full-load baseline and cannot absorb a per-session leak.
            report['server_cold_baseline'] = report['server_before']
            warm = core._Runtime()
            warm_config = NaviSchedCacheClientConfig(diagnostic_nodes=[('127.0.0.1', port)], replicas=1)
            warm.start('isolated_single_stream_warmup', 'navi_sched.cache.client', runtime_config(warm_config), 0)
            warm_node = core._Node(); warm_node.host, warm_node.port, warm_node.biz = '127.0.0.1', port, 'navi_sched.cache.server'
            reply = warm.call([warm_node], [request(core._Action.LIST, count+10)], 5000)[0]
            assert reply is not None and reply.status == 0
            warm.close()
            deadline, previous = time.monotonic()+30, None
            while time.monotonic()<deadline:
                process.stdin.write('stats\n'); process.stdin.flush(); sample = read_tag(process, 'STATS')
                signature = (sample['fds'], sample['socket_fds'], sample['owned_tcp_states'])
                if sample['socket_fds']==report['server_cold_baseline']['socket_fds'] and signature==previous:
                    break
                previous=signature; time.sleep(0.1)
            assert sample['socket_fds']==report['server_cold_baseline']['socket_fds'], 'Single-stream warmup did not release sockets'
            report['server_before'] = sample
            report['warmup_streams'] = 1
        client.start('isolated_session_client', 'navi_sched.cache.client', json.dumps(value), 0)
        started = time.monotonic(); admitted = []; batches = []
        for begin in range(0, count, batch):
            indices = list(range(begin, min(begin + batch, count)))
            requests = [request(core._Action.LIST, i) for i in indices]
            replies = client.call(nodes[begin:begin + len(indices)], requests, 10000 if capacity > 1024 else 1500)
            success = []
            for i, sent, reply in zip(indices, requests, replies):
                if reply is not None:
                    assert reply.status == 0 and reply.key_hash == sent.key_hash and reply.record_id == sent.record_id
                    success.append(i)
            admitted.extend(success); batches.append({'end': begin + len(indices), 'successful': len(success)})
        report['session_admission_seconds'] = time.monotonic() - started
        report['successful_distinct_remote_LIST'] = len(admitted)
        report['admission_batches'] = batches
        discovered = client.nodes('navi_sched.cache.server')
        assert {(node.host, node.port) for node in discovered} == set(endpoints)
        report['gig_static_distinct_nodes'] = len(discovered)
        stats_before = client.connection_stats()
        report['client_channel_entries'] = len(stats_before)
        report['distinct_channel_ids'] = len(set(stats_before))
        report['client_held'] = proc_stats(os.getpid())
        process.stdin.write('stats\n'); process.stdin.flush(); report['server_held'] = read_tag(process, 'STATS')
        report['queue_while_held'] = queue_observation()
        if capacity > 1024:
            assert len(admitted) == count and len(stats_before) == count
            assert report['server_held']['owned_established_tcp_sockets'] == count
            assert report['queue_while_held']['max_logged_processing'] >= count
            assert report['queue_while_held']['last_logged_inc']['queue'] == 0
            assert report['queue_while_held']['last_cap_skip'] is None
        if not session_only:
            # All application requests go through Runtime.call, ChannelR pipes and native dispatch.
            payloads = {i: hashlib.sha256(('payload-' + str(i)).encode()).digest() * 128 for i in admitted}
            chunks = {}
            for i in admitted:
                chunk = core._Chunk(); chunk.key_hash = request(core._Action.LIST, i).key_hash
                chunk.generation = 'generation-' + str(i); chunk.attempt_id = 'isolated-session-test'
                chunk.index = 0; chunk.offset = 0; chunk.length = len(payloads[i])
                chunk.previous_hash = core._prefix_root(chunk.key_hash, chunk.generation)
                chunk.content_hash = core._sha256(payloads[i]); chunk.chain_hash = chunk.calculate_hash(); chunks[i] = chunk
            phases = {}
            for action in (core._Action.RESERVE, core._Action.PUT, core._Action.GET):
                sent_nodes, requests = [], []
                for i in admitted:
                    chunk = chunks[i]; req = request(action, i, chunk.generation)
                    req.record_id = chunk.chain_hash; req.chunk = chunk
                    if action == core._Action.PUT:
                        req.data = payloads[i]
                    sent_nodes.append(nodes[i]); requests.append(req)
                tick = time.monotonic(); replies = client.call(sent_nodes, requests, 15000)
                assert len(replies) == len(requests)
                for i, req, reply in zip(admitted, requests, replies):
                    assert reply is not None and reply.status == 0 and reply.key_hash == req.key_hash
                    assert reply.record_id == req.record_id
                    if action == core._Action.GET:
                        assert reply.data == payloads[i] and core._sha256(reply.data) == chunks[i].content_hash
                phases[str(action)] = {'requests': len(requests), 'success': len(replies), 'seconds': time.monotonic() - tick}
            sent_nodes, requests = [], []
            for repeat in range(4):
                for i in reversed(admitted):
                    req = request(core._Action.LIST, i); req.record_id = 'repeat-' + str(repeat) + '-' + str(i)
                    sent_nodes.append(nodes[i]); requests.append(req)
            replies = client.call(sent_nodes, requests, 15000)
            assert all(reply is not None and reply.status == 0 and reply.key_hash == req.key_hash
                       and reply.record_id == req.record_id for req, reply in zip(requests, replies))
            report['multi_request_dispatch'] = {'requests': len(requests), 'all_unique_reply_slots_matched': True}
            report['payload_roundtrips'] = phases
        assert client.connection_stats() == stats_before
        report['persistent_channel_generations_stable'] = True
        report['client_after_io'] = proc_stats(os.getpid())
        process.stdin.write('stats\n'); process.stdin.flush(); report['server_after_io'] = read_tag(process, 'STATS')
        report['queue_after_io'] = queue_observation()
        if capacity == 1024:
            assert len(admitted) == 1023  # The persistent maintenance graph holds one slot.
            assert report['queue_after_io']['max_logged_processing'] == 1024
            assert report['queue_after_io']['last_cap_skip']['queue'] == count - 1023
        report.update(close_wave(client, process, port, count, report['server_before'], require_fd_baseline))
        client = None
        if waves == 2:
            assert capacity > 1024
            client = core._Runtime()
            client.start('isolated_session_second_wave', 'navi_sched.cache.client', json.dumps(value), 0)
            for begin in range(0, count, batch):
                indices = list(range(begin, min(begin + batch, count)))
                requests = [request(core._Action.LIST, i) for i in indices]
                replies = client.call(nodes[begin:begin + len(indices)], requests, 10000)
                assert all(reply is not None and reply.status == 0 and reply.key_hash == req.key_hash
                           for req, reply in zip(requests, replies))
            if not session_only:
                # Same server and StoreR; new client must still read every byte
                # after the first client's graph/heartbeat owners are reaped.
                read_nodes, requests = [], []
                for i in admitted:
                    req = request(core._Action.GET, i, chunks[i].generation)
                    req.chunk = chunks[i]; req.record_id = chunks[i].chain_hash
                    read_nodes.append(nodes[i]); requests.append(req)
                replies = client.call(read_nodes, requests, 15000)
                for i, reply in zip(admitted, replies):
                    assert reply is not None and reply.status == 0
                    assert reply.data == payloads[i] and core._sha256(reply.data)==chunks[i].content_hash
                report['second_wave_retained_payload_read'] = {'requests':len(requests), 'verified':len(replies),
                    'total_bytes':sum(map(len,payloads.values())), 'server_restarted':False}
            process.stdin.write('stats\n'); process.stdin.flush()
            report['second_wave_server_held'] = read_tag(process, 'STATS')
            report['second_wave_release'] = close_wave(client, process, port, count, report['server_before'], require_fd_baseline)
            client = None
            if require_fd_baseline:
                first_released = report['server_after_bounded_socket_release']
                second_released = report['second_wave_release']['server_after_bounded_socket_release']
                report['total_fd_growth_second_wave'] = second_released['fds']-first_released['fds']
                report['non_socket_fd_types_stable_second_wave'] = second_released['non_socket_fd_types']==first_released['non_socket_fd_types']
                assert report['total_fd_growth_second_wave']==0
                assert report['non_socket_fd_types_stable_second_wave']
            report['auxiliary_socket_fd_growth_second_wave'] = (
                report['second_wave_release']['retained_auxiliary_socket_fds'] - report['retained_auxiliary_socket_fds'])
        if observe_idle:
            idle_started = time.monotonic()
            idle_samples = []
            for target in (30, 60, 120):
                if target > observe_idle:
                    continue
                time.sleep(max(0, target - (time.monotonic() - idle_started)))
                process.stdin.write('stats\n'); process.stdin.flush()
                idle_samples.append({'idle_seconds': time.monotonic() - idle_started, 'server': read_tag(process, 'STATS')})
                Path('idle-fd-observations.json').write_text(json.dumps(idle_samples, indent=2) + '\n')
            report['independent_idle_observation'] = idle_samples
            report['idle_observation_scope'] = 'Separate fixed30/60/120s observations, not an extension of close acceptance bound.'
        report['status'] = 'PASS' if capacity > 1024 else 'CAP_CONFIRMED'
    finally:
        Path('real-stream-live-checkpoint.json').write_text(json.dumps(report, indent=2) + '\n')
        if client is not None:
            client.close()
        if process.poll() is None:
            process.stdin.write('stop\n'); process.stdin.flush()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait()
                raise RuntimeError('Only isolated test server required forced cleanup')
        report['server_exit_code'] = process.returncode
        child_log.close()
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server', action='store_true'); parser.add_argument('--capacity', type=int, default=8192)
    parser.add_argument('--observe-idle', type=int, choices=(0, 120), default=0)
    parser.add_argument('--session-only', action='store_true')
    parser.add_argument('--require-fd-baseline', action='store_true')
    parser.add_argument('--waves', type=int, choices=(1, 2), default=1)
    parser.add_argument('--count', type=int, default=1500); parser.add_argument('--batch', type=int, default=64)
    args = parser.parse_args()
    if args.server:
        server_main(args.capacity)
    else:
        result = exercise(args.count, args.capacity, args.batch, args.waves, args.session_only, args.observe_idle, args.require_fd_baseline)
        Path('real-stream-capacity.json').write_text(json.dumps(result, indent=2) + '\n')
        print('REAL_STREAM_RESULT=' + json.dumps(result), flush=True)

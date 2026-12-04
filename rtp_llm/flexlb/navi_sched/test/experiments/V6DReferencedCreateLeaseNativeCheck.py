from __future__ import annotations
import hashlib, inspect, json, textwrap, threading, types, unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from V6DReferencedCreateLeaseExperiment import DISCARD_SOURCE
import v6d.server.peers.vineyard.peer as dependency
from v6d.server.peers.vineyard.lease import VineyardLease
Scope=dependency.Scope
original=textwrap.dedent(inspect.getsource(dependency.VineyardPeer.discard))
assert hashlib.sha256(original.strip().encode()).hexdigest()=='66731f95a0fa28d68af812e2fc08a1390e18ee4c929d6c9be8c939834f301714'
candidate_source=DISCARD_SOURCE
namespace=dict(vars(dependency))
exec(compile(candidate_source,'<isolated-candidate-discard>','exec'),namespace)
class Storage:
    def __init__(self):
        self.deleted_names=[];self.deleted_blobs=[]
    def drop_names(self, keys, request_id):self.deleted_names.extend(keys)
    def del_metadata(self, **kwargs):pass
    def del_blob(self, *, ids, request_id):self.deleted_blobs.extend(item.id for item in ids)
class Peer(dependency.VineyardPeer):
    def __init__(self, keys=('key',), readers=0):
        # Intentionally bypass native server/RDMA initialization; all lease,
        # reference-count and expiry methods are real dependency methods.
        self._leases_lock=threading.Lock()
        self._creating_obj_lock=threading.Lock()
        self._leases={};self._obj_refcnt={}
        def make_meta(index):
            blob_id=dependency.ObjectID(100+index)
            meta=dependency.ObjectMeta.from_dict({'buffer_num':0,'size':1})
            blob=dependency.ObjectMeta.from_dict({'id':blob_id.to_string(),'buffer_num':0,'size':1})
            meta.add_buffer(blob)
            return meta
        self._local_creating_obj={key:make_meta(index)for index,key in enumerate(keys)}
        self._remote_creating_obj={};self.vineyard_server=Storage()
        self.creator=VineyardLease(list(keys),Scope.CREATE,
            [dependency.ObjectID.invalid_object_id() for key in keys],
            [[dependency.ObjectID(100+index)]for index,key in enumerate(keys)],
            request_id='creator')
        self._add_lease(self.creator.lease_id,self.creator)
        self.readers=[]
        for index in range(readers):
            reader=VineyardLease([keys[0]],Scope.READ,[dependency.ObjectID.invalid_object_id()],[[]],request_id=f'reader-{index}')
            self.readers.append(reader);self._add_lease(reader.lease_id,reader)
    def record_evictions(self,count):pass
Peer.discard=namespace['discard']


class RetainedCreateLeaseTests(unittest.IsolatedAsyncioTestCase):
    async def test_unpinned_create_cleanup_is_unchanged(self):
        peer = Peer()
        self.assertEqual(['key'], await peer.discard(peer.creator.lease_id))
        self.assertFalse(peer._leases)
        self.assertFalse(peer._local_creating_obj)
        self.assertEqual([100], peer.vineyard_server.deleted_blobs)

    async def test_reader_is_not_invalidated_and_expiry_retries_cleanup(self):
        peer = Peer(readers=1)
        self.assertEqual([], await peer.discard(peer.creator.lease_id))
        self.assertIn(peer.creator.lease_id, peer._leases)
        self.assertTrue(peer.creator.is_expired())
        self.assertEqual([], peer.vineyard_server.deleted_names)
        self.assertEqual([], peer.vineyard_server.deleted_blobs)
        await peer._cleanup_expired_leases()
        self.assertIn(peer.creator.lease_id, peer._leases)
        await peer.release(peer.readers[0].lease_id)
        await peer._cleanup_expired_leases()
        self.assertFalse(peer._leases)
        self.assertFalse(peer._local_creating_obj)
        self.assertEqual(['key'], peer.vineyard_server.deleted_names)
        self.assertEqual([100], peer.vineyard_server.deleted_blobs)

    async def test_multiple_readers_and_repeated_discard_preserve_counts(self):
        peer = Peer(readers=2)
        for unused in range(3):
            await peer.discard(peer.creator.lease_id)
            await peer._cleanup_expired_leases()
            self.assertEqual(3, peer._obj_refcnt['key'])
        await peer.release(peer.readers[0].lease_id)
        await peer._cleanup_expired_leases()
        self.assertIn(peer.creator.lease_id, peer._leases)
        self.assertEqual([], peer.vineyard_server.deleted_blobs)
        await peer.release(peer.readers[1].lease_id)
        await peer._cleanup_expired_leases()
        self.assertFalse(peer._local_creating_obj)
        self.assertEqual([100], peer.vineyard_server.deleted_blobs)

    async def test_old_discard_does_not_delete_a_new_generation(self):
        peer = Peer(readers=1)
        await peer.discard(peer.creator.lease_id)
        await peer.release(peer.readers[0].lease_id)
        await peer._cleanup_expired_leases()
        new_marker = object()
        peer._local_creating_obj['key'] = new_marker
        await peer.discard(peer.creator.lease_id)
        self.assertIs(new_marker, peer._local_creating_obj['key'])
        self.assertEqual([100], peer.vineyard_server.deleted_blobs)

    async def test_multi_key_retains_only_pinned_buffers(self):
        peer = Peer(keys=('pinned', 'unpinned'), readers=1)
        await peer.discard(peer.creator.lease_id)
        self.assertEqual([101], peer.vineyard_server.deleted_blobs)
        self.assertNotIn('unpinned', peer._local_creating_obj)
        self.assertEqual(['pinned'], peer.creator.object_key)
        await peer.release(peer.readers[0].lease_id)
        await peer._cleanup_expired_leases()
        self.assertFalse(peer._local_creating_obj)
        self.assertEqual([101, 100], peer.vineyard_server.deleted_blobs)

class AdditionalLeaseTests(unittest.IsolatedAsyncioTestCase):
    async def test_duplicate_keys_do_not_look_like_another_reader(self):
        peer = Peer(keys=('key', 'key'))
        await peer.discard(peer.creator.lease_id)
        self.assertNotIn(peer.creator.lease_id, peer._leases)
        self.assertFalse(peer._local_creating_obj)
        self.assertEqual([100, 101], peer.vineyard_server.deleted_blobs)

    async def test_duplicate_pinned_keys_keep_their_real_reference_count(self):
        peer = Peer(keys=('key', 'key'), readers=1)
        await peer.discard(peer.creator.lease_id)
        self.assertEqual(3, peer._obj_refcnt['key'])
        await peer.release(peer.readers[0].lease_id)
        await peer._cleanup_expired_leases()
        self.assertFalse(peer._leases)
        self.assertFalse(peer._local_creating_obj)
        self.assertEqual([100, 101], peer.vineyard_server.deleted_blobs)

    async def test_old_sealed_lease_does_not_retain_another_creators_marker(self):
        peer = Peer(readers=1)
        # This lease's buffer is 100; the current creator owns buffer 999.
        marker = types.SimpleNamespace(buffer_num=1, buffer=[
            types.SimpleNamespace(object_id=types.SimpleNamespace(id=999))])
        peer._local_creating_obj['key'] = marker
        await peer.discard(peer.creator.lease_id)
        self.assertNotIn(peer.creator.lease_id, peer._leases)
        self.assertIs(marker, peer._local_creating_obj['key'])
        self.assertEqual([], peer.vineyard_server.deleted_blobs)

    async def test_retained_creator_survives_until_last_reader_then_frees_once(self):
        peer = Peer(keys=('pinned', 'free'), readers=1)
        lease_id = peer.creator.lease_id
        await peer.discard(lease_id)
        for unused in range(4):
            await peer._cleanup_expired_leases()
            self.assertIn(lease_id, peer._leases)
            self.assertEqual([101], peer.vineyard_server.deleted_blobs)
        await peer.release(peer.readers[0].lease_id)
        await peer._cleanup_expired_leases()
        await peer._cleanup_expired_leases()
        self.assertFalse(peer._leases)
        self.assertEqual([101, 100], peer.vineyard_server.deleted_blobs)

class RemoteCreationTests(unittest.IsolatedAsyncioTestCase):
    async def test_remote_creator_is_retained_and_then_removed(self):
        peer = Peer(readers=1)
        peer._local_creating_obj.clear()
        peer._remote_creating_obj['key'] = {peer.creator.lease_id: object()}
        await peer.discard(peer.creator.lease_id)
        self.assertIn(peer.creator.lease_id, peer._leases)
        self.assertIn(peer.creator.lease_id, peer._remote_creating_obj['key'])
        await peer.release(peer.readers[0].lease_id)
        await peer._cleanup_expired_leases()
        self.assertFalse(peer._remote_creating_obj)
        self.assertFalse(peer._leases)

    async def test_another_remote_creators_marker_is_preserved(self):
        peer = Peer(readers=1)
        peer._local_creating_obj.clear()
        marker = object()
        peer._remote_creating_obj['key'] = {'other-creator': marker}
        await peer.discard(peer.creator.lease_id)
        self.assertNotIn(peer.creator.lease_id, peer._leases)
        self.assertIs(marker, peer._remote_creating_obj['key']['other-creator'])
        self.assertEqual([], peer.vineyard_server.deleted_blobs)
if __name__=='__main__':
    print(json.dumps(dict(native_module=dependency.__file__,original_discard_sha256=hashlib.sha256(original.strip().encode()).hexdigest(),candidate_discard_sha256=hashlib.sha256(candidate_source.encode()).hexdigest(),engine_changes=False)),flush=True)
    unittest.main(verbosity=2)

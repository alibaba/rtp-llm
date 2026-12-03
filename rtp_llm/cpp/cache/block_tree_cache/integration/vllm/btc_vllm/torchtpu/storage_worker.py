# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Serve KVCM Host payload requests on an engine-owned rank endpoint."""

from btc_vllm.torchtpu.rank_rpc import RankCommandServer


class RankStorageWorker:
    def __init__(self, backend, address, rank, rows, retain_mapping, memory, fd):
        self.registration = backend.register_worker(rank, rows.bounds, retain_mapping, memory, fd)
        try:
            self._server = RankCommandServer(address, rank, self.registration.execute, self.registration.close)
        except BaseException:
            self.registration.close()
            raise
        self.endpoint = self._server.endpoint

    def close(self):
        if self._server is not None:
            self._server.close()
            self._server = None
        return self.registration.safe_to_unmap

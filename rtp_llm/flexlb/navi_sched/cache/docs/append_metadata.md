# Append 的元数据定位与数据校验

冷客户端首次追加已有 flat key、新 file leaf 或已刷新换代的 file 时，只需要确定 generation、下一 chunk 编号、offset 和前驱链 hash。此前这些路径调用 `_get`，会下载完整旧 prefix，造成没有用户读取的客户端仍出现 payload GET。已有本地 position 的热 append 没有这次读取。

现在 `_prime_append_position` 复用向全部已订阅节点发送的 LIST，以及已有的删除 generation witness 校验。LIST 只返回仍拥有且实际存在的 chunk header；服务端检查 authoritative memory-cache presence、过期时间、长度及保存的 content hash。客户端验证 key、header hash、generation 和链连接，选最长连续 end offset；相同长度选 tip chain hash 字典序最小者，和 native `PrefixCollector::finish` 完全一致。file head 使用同一选择器，避免相同长度时选择规则不同。

该结果只用于定位追加位置，不是 payload 已重新校验的证明。实际 `get` / `get_file` 仍逐 chunk 检查 payload SHA256、长度、header hash 和前驱链，并只交付可验证的连续前缀。若 LIST 后数据被淘汰、损坏或节点离开，可以 miss 或返回较短前缀，不能交付损坏数据。SPI 的对象 metadata/framing、已提交 tip 校验和兼容旧对象读取仍下载其必要 payload，没有把所有 `_get` 替换为 header 查询。

删除 fence 不变：查询时过滤已删除 generation；查询后发生删除，后续 RESERVE/PUT 仍由服务端拒绝。丢失 ACK 的 pending append 保留原 operation identity、起点及相同数据重试约束，metadata refresh 不得推进或覆盖它。此优化没有增加 tail CAS，也不提供并发 writer 共识；继续要求调用方串行化一个 key/file 的 writer。部分节点不可用时只基于当前可见链，和原有最长前缀读取的可用性边界一致。

`test_append_metadata.py` 对照实际 native PrefixCollector 验证多 generation、分叉、相同长度不同 chunk 数、缺中间块和随机顺序；独立 native 三节点验证冷/热 append 不发送 GET、file 换代与 sibling 保留、删除 fence、pending 相同数据重试和损坏 payload 只交付正确前缀。测试还覆盖全部 metadata 查询失败时禁止发送 PUT。原有 `test_python.py`、`test_files.py` 和 H3 `test_checkpoint.py` 继续验证读取、删除及 SPI 行为。

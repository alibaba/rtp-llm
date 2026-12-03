# 原生构建与依赖补丁

原生构建使用 `build_native.py`，不要直接编译未应用依赖补丁的 core 再打生产包。AIOS 工作区须已把本模块映射到 `//aios/navi_sched/cache`；通用 KMonitor 源码基线固定在 `patches/kmonitor-graceful-shutdown-20261203.json`。

在已有受控构建环境中保留它原来的工具链、仓库覆盖和 ABI 参数，例如当前已验证的 GCC / release / new_abi / Python 3.12 配置：

```sh
python3 packaging/build_native.py \
  --source-root "$AIOS_ROOT" --output "$CANDIDATE" \
  --cache-source-revision "$CACHE_REVISION" -- \
  bazel build --config=gcc --config=release --config=new_abi --config=py312 \
  --profile="$GET_TEMP_DATA_PATH/cache-native-profile.json.gz" \
  //aios/navi_sched/cache:python/navi_sched/cache/_navi_sched_cache_core.so
```

入口复用 AIOS 工作区上一级的 `build.lock`，在锁内检查精确源码 hash、自动应用补丁、构建并生成 `_native_build.json`，最后恢复本轮修改的依赖文件。源文件发生意外变化时拒绝覆盖。未知基线、未知 SDK commit 或动态链接 KMonitor 时也拒绝继续，须先更新并验证依赖接入。

产物记录 core SHA、SDK commit、补丁 SHA、补丁前后源文件 SHA，以及生产原生源码逐文件 hash。`build_wheel.py` 验证这份 provenance 后才允许打包；测试目录与 Python、文档、打包脚本不属于生产 C++ 指纹，修改这些文件无需重新编译相同的 core。wheel 内另记录 strip 后的 core SHA。

回归入口为 `//aios/navi_sched/cache:cache_operation_test` 的 `CacheMetricsExitDeathTest.*` 和 `CacheMetricsShutdownTest.*`，以及通用 SDK 的 `MetricsSystemTest.*`、`KMonitorWorkerTest.*`、`KMonitorTest.*`。退出测试冻结 SDK 原有计时器，填满 64 个延迟发布样本，追加读取和删除事件后直接正常退出；不通过等待后台采样来规避问题。

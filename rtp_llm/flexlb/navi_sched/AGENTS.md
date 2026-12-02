# 开发约定

## Navi 开发规范

涉及 Navi 图、Resource、Kernel、Data/Type、RPC、订阅、异步回调、pipe、常驻图或生命周期时，先阅读并遵循 [Navi 分布式应用开发规范](docs/distributed_application_development.md)。

基础组件优先复用 autil / Alibaba 工程已有组件；不得擅自增加 RPC、线程池、轮询器或后台角色。用户新增或纠正规范、框架接口变化以及相关代码引入新范式时，在同一改动中同步维护规范、示例与相关测试。规范只讲 Navi 设计与通用范式，具体应用逻辑单独记录。用户最新明确要求优先于旧计划和实验目标。

命名区分对外与内部：对外暴露的名称必须加项目名称前缀，便于集成方区分；内部组件使用表达职责的简名，不重复添加项目前缀。

## 用户确认的交付与发布约束

- 后续 NaviSched 与 cache 代码提交到 `flexlb_adapt`；不再提交到 `navi_sched_tpu`。
- Navi 应用不自行注册、发布或注销服务；服务发布由 Whale/Carbon 负责。应用只监听和提供健康检查，客户端通过 GIG 订阅。禁止应用内 PublisherR、自注册开关及 VIP 发布凭据。
- 缓存最终仅保留一个部署，机房须与 H3 推理服务一致，不得自行跨机房迁移。

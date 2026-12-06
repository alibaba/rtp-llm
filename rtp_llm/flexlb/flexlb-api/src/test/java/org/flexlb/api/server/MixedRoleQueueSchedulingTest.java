package org.flexlb.api.server;

import io.grpc.netty.NettyChannelBuilder;
import io.grpc.netty.NettyServerBuilder;
import org.flexlb.api.ServerScheduleLatencyRecorder;
import org.flexlb.api.metrics.ApiMetricsReporter;
import org.flexlb.api.protocol.FlexlbScheduleProtocol.FlexlbScheduleRequestPB;
import org.flexlb.api.protocol.FlexlbScheduleProtocol.FlexlbServerStatusPB;
import org.flexlb.api.protocol.FlexlbScheduleProtocol.ScheduleRolePB;
import org.flexlb.api.protocol.FlexlbServiceGrpc;
import org.flexlb.balance.strategy.RequestRouteSelector;
import org.flexlb.config.service.ModelMetaConfig;
import org.flexlb.config.service.RoleType;
import org.flexlb.master.MasterStatusService;
import org.flexlb.mock.FlexLBMockTestBase;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import java.util.List;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

/**
 * Exercises explicit and default role selection through gRPC and the QUEUE scheduler.
 */
class MixedRoleQueueSchedulingTest extends FlexLBMockTestBase {
    private final ModelMetaConfig model = mock(ModelMetaConfig.class);

    @Override
    protected RequestRouteSelector createRouter() {
        when(model.requiredRoles()).thenReturn(List.of(RoleType.PREFILL, RoleType.ENCODER));
        return createProductionRouter(model);
    }

    @ParameterizedTest
    @CsvSource({"true,true", "false,true", "true,false", "false,false"})
    void queueHonorsExplicitAndDefaultMixedRoles(boolean explicitRoles, boolean encoderAvailable)
            throws Exception {
        if (encoderAvailable) {
            publishEndpoint(RoleType.ENCODER, "127.0.0.2", 8800, 8801, 0L, 0L, 0L);
        } else {
            config.getRequestLifecycle().setDispatchTimeoutMs(1000L);
        }
        var service =
                FlexlbServiceTestSupport.create(
                        scheduler,
                        requestRegistry(),
                        mock(MasterStatusService.class),
                        mock(ApiMetricsReporter.class),
                        mock(FlexlbGrpcForwarder.class),
                        configService,
                        mock(ServerScheduleLatencyRecorder.class),
                        createRequestSchedulerReporter());
        service.configureModel(model);
        var request =
                FlexlbScheduleRequestPB.newBuilder()
                        .setRequestId(94001L)
                        .setModel("mock-model")
                        .setSeqLen(8)
                        .setMaxNewTokens(1);
        if (explicitRoles) {
            request.addScheduleRoles(ScheduleRolePB.SCHEDULE_ROLE_PREFILL)
                    .addScheduleRoles(ScheduleRolePB.SCHEDULE_ROLE_ENCODER);
        }

        var server = NettyServerBuilder.forPort(0).addService(service).build().start();
        try {
            var channel =
                    NettyChannelBuilder.forAddress("127.0.0.1", server.getPort())
                            .usePlaintext()
                            .build();
            try {
                var response =
                        FlexlbServiceGrpc.newBlockingStub(channel)
                                .withDeadlineAfter(5, TimeUnit.SECONDS)
                                .schedule(request.build());
                if (!encoderAvailable) {
                    assertFalse(response.getSuccess(), "Encoder is unavailable");
                    assertEquals(0, response.getServerStatusCount());
                    return;
                }
                assertTrue(response.getSuccess(), response.getErrorMessage());
                assertEquals(
                        List.of(RoleType.ENCODER.getCode(), RoleType.PREFILL.getCode()),
                        response.getServerStatusList().stream()
                                .map(FlexlbServerStatusPB::getRole)
                                .sorted()
                                .toList());
            } finally {
                channel.shutdownNow().awaitTermination(5, TimeUnit.SECONDS);
            }
        } finally {
            server.shutdownNow().awaitTermination(5, TimeUnit.SECONDS);
        }
    }
}

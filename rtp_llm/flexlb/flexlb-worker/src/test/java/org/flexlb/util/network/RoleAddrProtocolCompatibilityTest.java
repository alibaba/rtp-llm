package org.flexlb.util.network;

import com.google.protobuf.DescriptorProtos;
import com.google.protobuf.Descriptors;
import com.google.protobuf.DynamicMessage;
import com.google.protobuf.Int32Value;
import com.google.protobuf.WrappersProto;
import org.flexlb.config.service.RoleType;
import org.flexlb.worker.rpc.RoleTypeProtoConverter;
import org.flexlb.worker.rpc.protocol.EngineRpcService;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * Checks role and address fields against the existing wire protocol.
 */
class RoleAddrProtocolCompatibilityTest {
    private static final List<RoleType> LEGACY_ROLE_ADDR_ROLES =
            List.of(
                    RoleType.PDFUSION,
                    RoleType.PREFILL,
                    RoleType.DECODE,
                    RoleType.VIT,
                    RoleType.FRONTEND);

    @Test
    void descriptorPreservesDsv4FieldsAndAddsExtensionFields() {
        Descriptors.Descriptor roleAddr = EngineRpcService.RoleAddrPB.getDescriptor();
        Descriptors.Descriptor generateConfig = EngineRpcService.GenerateConfigPB.getDescriptor();
        Descriptors.Descriptor worker = EngineRpcService.WorkerStatusPB.getDescriptor();
        Descriptors.Descriptor task = EngineRpcService.TaskInfoPB.getDescriptor();

        assertEquals(
                Descriptors.FieldDescriptor.Type.ENUM, roleAddr.findFieldByNumber(1).getType());
        assertEquals(
                Descriptors.FieldDescriptor.Type.STRING, roleAddr.findFieldByNumber(5).getType());
        assertNull(generateConfig.findFieldByNumber(55));
        assertEquals(
                Descriptors.FieldDescriptor.Type.STRING, worker.findFieldByNumber(1).getType());
        assertEquals(Descriptors.FieldDescriptor.Type.ENUM, worker.findFieldByNumber(20).getType());
        assertEquals(Descriptors.FieldDescriptor.Type.BOOL, task.findFieldByNumber(9).getType());
        assertEquals(Descriptors.FieldDescriptor.Type.ENUM, task.findFieldByNumber(12).getType());
    }

    @Test
    void dualRoleAddrPayloadIsReadableByDsv4Descriptor() throws Exception {
        Descriptors.Descriptor legacy = legacyRoleAddrDescriptor();
        for (RoleType role : LEGACY_ROLE_ADDR_ROLES) {
            EngineRpcService.RoleAddrPB payload =
                    EngineRpcService.RoleAddrPB.newBuilder()
                            .setRole(toRoleAddrProto(role))
                            .setRoleStr(role.getCode())
                            .setIp("127.0.0.1")
                            .setGrpcPort(9000)
                            .build();

            DynamicMessage oldReader = DynamicMessage.parseFrom(legacy, payload.toByteArray());
            assertEquals(
                    toRoleAddrProto(role).getNumber(),
                    ((Descriptors.EnumValueDescriptor)
                                    oldReader.getField(legacy.findFieldByNumber(1)))
                            .getNumber());
        }
    }

    @Test
    void encoderRoleAddrUsesNewEnumValueAndRoundTrips() throws Exception {
        assertEquals(0, EngineRpcService.RoleAddrPB.RoleType.PDFUSION.getNumber());
        assertEquals(1, EngineRpcService.RoleAddrPB.RoleType.PREFILL.getNumber());
        assertEquals(2, EngineRpcService.RoleAddrPB.RoleType.DECODE.getNumber());
        assertEquals(3, EngineRpcService.RoleAddrPB.RoleType.VIT.getNumber());
        assertEquals(4, EngineRpcService.RoleAddrPB.RoleType.FRONTEND.getNumber());

        EngineRpcService.RoleAddrPB addr =
                EngineRpcService.RoleAddrPB.newBuilder()
                        .setRole(toRoleAddrProto(RoleType.ENCODER))
                        .setRoleStr("ENCODER")
                        .build();

        assertEquals(5, addr.getRoleValue());
        assertEquals(RoleType.ENCODER, fromRoleAddr(addr));
        assertEquals(
                RoleType.ENCODER,
                fromRoleAddr(EngineRpcService.RoleAddrPB.parseFrom(addr.toByteArray())));
    }

    @Test
    void currentRoleAddrReaderAcceptsDsv4PayloadAndRejectsConflict() throws Exception {
        Descriptors.Descriptor legacy = legacyRoleAddrDescriptor();
        for (RoleType role : LEGACY_ROLE_ADDR_ROLES) {
            DynamicMessage oldWriter =
                    DynamicMessage.newBuilder(legacy)
                            .setField(
                                    legacy.findFieldByNumber(1),
                                    legacy.findEnumTypeByName("RoleType")
                                            .findValueByNumber(toRoleAddrProto(role).getNumber()))
                            .build();
            EngineRpcService.RoleAddrPB parsed =
                    EngineRpcService.RoleAddrPB.parseFrom(oldWriter.toByteArray());
            assertEquals(role, fromRoleAddr(parsed));
        }

        assertThrows(
                IllegalArgumentException.class,
                () ->
                        fromRoleAddr(
                                EngineRpcService.RoleAddrPB.newBuilder()
                                        .setRole(EngineRpcService.RoleAddrPB.RoleType.PREFILL)
                                        .setRoleStr("DECODE")
                                        .build()));
    }

    @Test
    void dualWorkerStatusPayloadIsReadableByDsv4Descriptor() throws Exception {
        Descriptors.Descriptor legacy = legacyWorkerStatusDescriptor();
        EngineRpcService.TaskInfoPB running =
                EngineRpcService.TaskInfoPB.newBuilder()
                        .setRequestId(42)
                        .setRequestIdStr("42")
                        .setIsWaiting(false)
                        .setPhase(EngineRpcService.TaskPhase.TASK_PHASE_RUNNING)
                        .build();
        EngineRpcService.WorkerStatusPB payload =
                EngineRpcService.WorkerStatusPB.newBuilder()
                        .setRole("RoleType.PREFILL")
                        .setRoleType(EngineRpcService.RoleTypePB.ROLE_TYPE_PREFILL)
                        .addRunningTaskInfo(running)
                        .build();

        DynamicMessage oldReader = DynamicMessage.parseFrom(legacy, payload.toByteArray());
        assertEquals("RoleType.PREFILL", oldReader.getField(legacy.findFieldByNumber(1)));
        DynamicMessage oldTask =
                (DynamicMessage) ((List<?>) oldReader.getField(legacy.findFieldByNumber(3))).get(0);
        assertFalse(
                (Boolean) oldTask.getField(oldTask.getDescriptorForType().findFieldByNumber(9)));
    }

    @Test
    void currentWorkerStatusReaderAcceptsDsv4Payload() throws Exception {
        Descriptors.Descriptor legacy = legacyWorkerStatusDescriptor();
        Descriptors.Descriptor legacyTask = legacy.findFieldByNumber(3).getMessageType();
        DynamicMessage waiting =
                DynamicMessage.newBuilder(legacyTask)
                        .setField(legacyTask.findFieldByNumber(1), 7L)
                        .setField(legacyTask.findFieldByNumber(9), true)
                        .build();
        DynamicMessage oldWriter =
                DynamicMessage.newBuilder(legacy)
                        .setField(legacy.findFieldByNumber(1), "RoleType.DECODE")
                        .addRepeatedField(legacy.findFieldByNumber(3), waiting)
                        .build();

        EngineRpcService.WorkerStatusPB parsed =
                EngineRpcService.WorkerStatusPB.parseFrom(oldWriter.toByteArray());

        assertEquals(RoleType.DECODE, RoleTypeProtoConverter.fromWorkerStatus(parsed));
        assertEquals(true, parsed.getRunningTaskInfo(0).getIsWaiting());
        assertEquals(
                EngineRpcService.TaskPhase.TASK_PHASE_PENDING,
                parsed.getRunningTaskInfo(0).getPhase());
    }

    @Test
    void legacyForceBatchField55SurvivesCurrentUnknownFieldRoundTrip() throws Exception {
        Descriptors.Descriptor legacy = legacyGenerateConfigDescriptor();
        Descriptors.FieldDescriptor legacyForceBatch = legacy.findFieldByNumber(55);

        DynamicMessage oldWriter =
                DynamicMessage.newBuilder(legacy)
                        .setField(
                                legacyForceBatch,
                                DynamicMessage.newBuilder(Int32Value.getDescriptor())
                                        .setField(
                                                Int32Value.getDescriptor().findFieldByNumber(1), 1)
                                        .build())
                        .build();
        EngineRpcService.GenerateConfigPB parsed =
                EngineRpcService.GenerateConfigPB.parseFrom(oldWriter.toByteArray());
        assertFalse(parsed.getUnknownFields().getField(55).getLengthDelimitedList().isEmpty());

        DynamicMessage oldReader = DynamicMessage.parseFrom(legacy, parsed.toByteArray());
        assertEquals(
                1,
                ((DynamicMessage) oldReader.getField(legacyForceBatch))
                        .getField(Int32Value.getDescriptor().findFieldByNumber(1)));
    }

    private static Descriptors.Descriptor legacyRoleAddrDescriptor() throws Exception {
        DescriptorProtos.DescriptorProto message =
                DescriptorProtos.DescriptorProto.newBuilder()
                        .setName("RoleAddrPB")
                        .addEnumType(roleEnum("RoleType", ""))
                        .addField(
                                field(
                                        "role",
                                        1,
                                        DescriptorProtos.FieldDescriptorProto.Type.TYPE_ENUM,
                                        ".legacy.RoleAddrPB.RoleType"))
                        .addField(
                                field(
                                        "ip",
                                        2,
                                        DescriptorProtos.FieldDescriptorProto.Type.TYPE_STRING,
                                        null))
                        .addField(
                                field(
                                        "http_port",
                                        3,
                                        DescriptorProtos.FieldDescriptorProto.Type.TYPE_INT32,
                                        null))
                        .addField(
                                field(
                                        "grpc_port",
                                        4,
                                        DescriptorProtos.FieldDescriptorProto.Type.TYPE_INT32,
                                        null))
                        .build();
        DescriptorProtos.FileDescriptorProto file =
                DescriptorProtos.FileDescriptorProto.newBuilder()
                        .setName("legacy_role_addr.proto")
                        .setPackage("legacy")
                        .setSyntax("proto3")
                        .addMessageType(message)
                        .build();
        return Descriptors.FileDescriptor.buildFrom(file, new Descriptors.FileDescriptor[0])
                .findMessageTypeByName("RoleAddrPB");
    }

    private static DescriptorProtos.EnumDescriptorProto roleEnum(String name, String prefix) {
        DescriptorProtos.EnumDescriptorProto.Builder builder =
                DescriptorProtos.EnumDescriptorProto.newBuilder().setName(name);
        for (RoleType role : LEGACY_ROLE_ADDR_ROLES) {
            builder.addValue(
                    DescriptorProtos.EnumValueDescriptorProto.newBuilder()
                            .setName(prefix + role.name())
                            .setNumber(toRoleAddrProto(role).getNumber()));
        }
        return builder.build();
    }

    private static EngineRpcService.RoleAddrPB.RoleType toRoleAddrProto(RoleType role) {
        return switch (role) {
            case PDFUSION -> EngineRpcService.RoleAddrPB.RoleType.PDFUSION;
            case PREFILL -> EngineRpcService.RoleAddrPB.RoleType.PREFILL;
            case DECODE -> EngineRpcService.RoleAddrPB.RoleType.DECODE;
            case VIT -> EngineRpcService.RoleAddrPB.RoleType.VIT;
            case ENCODER -> EngineRpcService.RoleAddrPB.RoleType.ENCODER;
            case FRONTEND -> EngineRpcService.RoleAddrPB.RoleType.FRONTEND;
        };
    }

    private static DescriptorProtos.FieldDescriptorProto field(
            String name,
            int number,
            DescriptorProtos.FieldDescriptorProto.Type type,
            String typeName) {
        DescriptorProtos.FieldDescriptorProto.Builder builder =
                DescriptorProtos.FieldDescriptorProto.newBuilder()
                        .setName(name)
                        .setNumber(number)
                        .setLabel(DescriptorProtos.FieldDescriptorProto.Label.LABEL_OPTIONAL)
                        .setType(type);
        if (typeName != null) {
            builder.setTypeName(typeName);
        }
        return builder.build();
    }

    private static Descriptors.Descriptor legacyWorkerStatusDescriptor() throws Exception {
        DescriptorProtos.DescriptorProto task =
                DescriptorProtos.DescriptorProto.newBuilder()
                        .setName("TaskInfoPB")
                        .addField(
                                field(
                                        "request_id",
                                        1,
                                        DescriptorProtos.FieldDescriptorProto.Type.TYPE_INT64,
                                        null))
                        .addField(
                                field(
                                        "is_waiting",
                                        9,
                                        DescriptorProtos.FieldDescriptorProto.Type.TYPE_BOOL,
                                        null))
                        .build();
        DescriptorProtos.DescriptorProto worker =
                DescriptorProtos.DescriptorProto.newBuilder()
                        .setName("WorkerStatusPB")
                        .addField(
                                field(
                                        "role",
                                        1,
                                        DescriptorProtos.FieldDescriptorProto.Type.TYPE_STRING,
                                        null))
                        .addField(
                                repeatedField(
                                        "running_task_info",
                                        3,
                                        DescriptorProtos.FieldDescriptorProto.Type.TYPE_MESSAGE,
                                        ".legacy_status.TaskInfoPB"))
                        .build();
        DescriptorProtos.FileDescriptorProto file =
                DescriptorProtos.FileDescriptorProto.newBuilder()
                        .setName("legacy_worker_status.proto")
                        .setPackage("legacy_status")
                        .setSyntax("proto3")
                        .addMessageType(task)
                        .addMessageType(worker)
                        .build();
        return Descriptors.FileDescriptor.buildFrom(file, new Descriptors.FileDescriptor[0])
                .findMessageTypeByName("WorkerStatusPB");
    }

    private static DescriptorProtos.FieldDescriptorProto repeatedField(
            String name,
            int number,
            DescriptorProtos.FieldDescriptorProto.Type type,
            String typeName) {
        return field(name, number, type, typeName).toBuilder()
                .setLabel(DescriptorProtos.FieldDescriptorProto.Label.LABEL_REPEATED)
                .build();
    }

    private static Descriptors.Descriptor legacyGenerateConfigDescriptor() throws Exception {
        DescriptorProtos.DescriptorProto message =
                DescriptorProtos.DescriptorProto.newBuilder()
                        .setName("GenerateConfigPB")
                        .addField(
                                field(
                                        "force_batch",
                                        55,
                                        DescriptorProtos.FieldDescriptorProto.Type.TYPE_MESSAGE,
                                        ".google.protobuf.Int32Value"))
                        .addField(
                                field(
                                        "batch_group_timeout",
                                        56,
                                        DescriptorProtos.FieldDescriptorProto.Type.TYPE_MESSAGE,
                                        ".google.protobuf.Int32Value"))
                        .build();
        DescriptorProtos.FileDescriptorProto file =
                DescriptorProtos.FileDescriptorProto.newBuilder()
                        .setName("legacy_generate_config.proto")
                        .setPackage("legacy_generate_config")
                        .setSyntax("proto3")
                        .addDependency("google/protobuf/wrappers.proto")
                        .addMessageType(message)
                        .build();
        return Descriptors.FileDescriptor.buildFrom(
                        file, new Descriptors.FileDescriptor[] {WrappersProto.getDescriptor()})
                .findMessageTypeByName("GenerateConfigPB");
    }

    private static RoleType fromRoleAddr(EngineRpcService.RoleAddrPB addr) {
        RoleType resolved = null;
        if (!addr.getRoleStr().isEmpty()) {
            resolved = RoleType.fromString(addr.getRoleStr());
            if (resolved == null) {
                throw new IllegalArgumentException(
                        "unknown RoleAddrPB role_str='" + addr.getRoleStr() + "'");
            }
        }
        if (addr.getRole() != EngineRpcService.RoleAddrPB.RoleType.PDFUSION) {
            RoleType candidate = fromRoleAddrProto(addr.getRole());
            if (resolved != null && resolved != candidate) {
                throw new IllegalArgumentException(
                        "conflicting RoleAddrPB role: resolved="
                                + resolved
                                + ", candidate="
                                + candidate);
            }
            resolved = candidate;
        }
        return resolved != null ? resolved : RoleType.PDFUSION;
    }

    private static RoleType fromRoleAddrProto(EngineRpcService.RoleAddrPB.RoleType role) {
        return switch (role) {
            case PDFUSION -> RoleType.PDFUSION;
            case PREFILL -> RoleType.PREFILL;
            case DECODE -> RoleType.DECODE;
            case VIT -> RoleType.VIT;
            case FRONTEND -> RoleType.FRONTEND;
            case ENCODER -> RoleType.ENCODER;
            case UNRECOGNIZED ->
                    throw new IllegalArgumentException("unknown RoleAddrPB role: " + role);
        };
    }
}

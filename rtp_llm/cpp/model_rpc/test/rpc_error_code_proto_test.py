import unittest

from google.protobuf.descriptor import FieldDescriptor

from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 import (  # type: ignore
    ErrorCodePB,
    GenerateConfigPB,
    GenerateInputPB,
    P2PConnectorBroadcastTpRequestPB,
    RpcErrorPB,
    SideChannelPayloadPB,
)


class RpcErrorCodeProtoTest(unittest.TestCase):
    def test_writeback_worker_rank_preserves_forward_transport_budget_field(self):
        fields = P2PConnectorBroadcastTpRequestPB.DESCRIPTOR.fields_by_name
        self.assertEqual(fields["communication_timeout_ms"].number, 15)
        self.assertEqual(fields["lease_operation"].number, 16)
        self.assertEqual(fields["worker_rank"].number, 17)
        request = P2PConnectorBroadcastTpRequestPB(
            communication_timeout_ms=5000, worker_rank=3
        )
        parsed = P2PConnectorBroadcastTpRequestPB.FromString(request.SerializeToString())
        self.assertEqual(parsed.communication_timeout_ms, 5000)
        self.assertEqual(parsed.worker_rank, 3)

    def test_master_enqueue_flag_uses_independent_wire_field_13(self):
        fields = GenerateInputPB.DESCRIPTOR.fields_by_name
        self.assertEqual(fields["multimodal_token_layout"].number, 11)
        self.assertEqual(fields["v41_inputs"].number, 12)
        self.assertEqual(fields["enqueued_by_master"].number, 13)
        # Field 13, wire type 0, boolean true; independent of generated constants.
        parsed = GenerateInputPB.FromString(bytes((0x68, 0x01)))
        self.assertTrue(parsed.enqueued_by_master)
        self.assertEqual(parsed.SerializeToString(), bytes((0x68, 0x01)))

    def test_request_level_p2p_writeback_uses_presence_aware_wire_field(self):
        fields = GenerateConfigPB.DESCRIPTOR.fields_by_name
        self.assertEqual(fields["top_logprobs"].number, 79)
        self.assertEqual(fields["return_logprobs"].number, 80)
        field = fields["enable_p2p_writeback"]
        self.assertEqual(field.number, 81)
        self.assertEqual(field.message_type.full_name, "google.protobuf.BoolValue")

        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                config = GenerateConfigPB()
                config.enable_p2p_writeback.value = enabled
                parsed = GenerateConfigPB.FromString(config.SerializeToString())
                self.assertTrue(parsed.HasField("enable_p2p_writeback"))
                self.assertEqual(parsed.enable_p2p_writeback.value, enabled)

    def test_prompt_logits_and_writeback_accounting_keep_independent_wire_fields(self):
        fields = SideChannelPayloadPB.DESCRIPTOR.fields_by_name
        self.assertEqual(fields["prompt_logits"].number, 14)
        self.assertEqual(fields["frontend_context_token_num"].number, 15)
        self.assertEqual(fields["first_token_time_us"].number, 19)
        self.assertEqual(fields["writeback_first_use_len"].number, 20)
        payload = SideChannelPayloadPB(frontend_context_token_num=17, writeback_first_use_len=256)
        payload.prompt_logits.SetInParent()
        parsed = SideChannelPayloadPB.FromString(payload.SerializeToString())
        self.assertTrue(parsed.HasField("prompt_logits"))
        self.assertEqual(parsed.frontend_context_token_num, 17)
        self.assertEqual(parsed.writeback_first_use_len, 256)

    def test_invalid_params_is_declared_and_round_trips(self):
        self.assertEqual(ErrorCodePB.Value("INVALID_PARAMS"), 26)

        serialized = RpcErrorPB(
            error_code=ErrorCodePB.INVALID_PARAMS,
            error_message="invalid zero-prefill config",
        ).SerializeToString()
        parsed = RpcErrorPB.FromString(serialized)

        self.assertEqual(parsed.error_code, ErrorCodePB.INVALID_PARAMS)
        self.assertEqual(ErrorCodePB.Name(parsed.error_code), "INVALID_PARAMS")
        self.assertEqual(parsed.error_message, "invalid zero-prefill config")

    def test_execution_exception_is_declared_and_round_trips(self):
        self.assertEqual(ErrorCodePB.Value("EXECUTION_EXCEPTION"), 27)

        serialized = RpcErrorPB(
            error_code=ErrorCodePB.EXECUTION_EXCEPTION,
            error_message="handler threw",
        ).SerializeToString()
        parsed = RpcErrorPB.FromString(serialized)

        self.assertEqual(parsed.error_code, ErrorCodePB.EXECUTION_EXCEPTION)
        self.assertEqual(ErrorCodePB.Name(parsed.error_code), "EXECUTION_EXCEPTION")
        self.assertEqual(parsed.error_message, "handler threw")

    def test_existing_wire_error_ids_keep_their_meaning(self):
        for wire_id, expected in (
            (26, ErrorCodePB.INVALID_PARAMS),
            (27, ErrorCodePB.EXECUTION_EXCEPTION),
            (28, ErrorCodePB.HIDDEN_STATE_CAPTURE_BACKPRESSURE),
        ):
            with self.subTest(wire_id=wire_id):
                # These bytes are independent of the generated enum values.
                encoded = bytes((0x08, wire_id))
                parsed = RpcErrorPB.FromString(encoded)
                self.assertEqual(parsed.error_code, expected)
                self.assertEqual(parsed.SerializeToString(), encoded)

    def test_admission_errors_round_trip_as_per_item_errors(self):
        for name, wire_id in (
            ("CONCURRENCY_LIMIT_ERROR", 409),
            ("PRIORITY_PREEMPTED", 8429),
        ):
            with self.subTest(name=name):
                error = RpcErrorPB(error_code=ErrorCodePB.Value(name))
                self.assertEqual(error.error_code, wire_id)
                parsed = RpcErrorPB.FromString(error.SerializeToString())
                self.assertEqual(ErrorCodePB.Name(parsed.error_code), name)

    def test_disk_cache_and_prefill_only_keep_independent_wire_fields(self):
        fields = GenerateConfigPB.DESCRIPTOR.fields_by_name
        self.assertEqual(fields["enable_disk_cache"].number, 74)
        self.assertEqual(fields["enable_disk_cache"].type, FieldDescriptor.TYPE_BOOL)
        self.assertEqual(fields["aux_info"].number, 75)
        self.assertEqual(
            fields["aux_info"].message_type.full_name, "google.protobuf.BoolValue"
        )
        self.assertEqual(fields["prefill_only"].number, 76)
        for disk_cache in (False, True):
            for prefill_only in (False, True):
                with self.subTest(disk_cache=disk_cache, prefill_only=prefill_only):
                    config = GenerateConfigPB(
                        max_new_tokens=0,
                        enable_disk_cache=disk_cache,
                        prefill_only=prefill_only,
                    )
                    parsed = GenerateConfigPB.FromString(config.SerializeToString())
                    self.assertEqual(parsed.enable_disk_cache, disk_cache)
                    self.assertEqual(parsed.prefill_only, prefill_only)
                    self.assertEqual(parsed.max_new_tokens, 0)

    def test_capture_hidden_states_has_an_independent_opt_in_wire_field(self):
        fields = GenerateConfigPB.DESCRIPTOR.fields_by_name
        self.assertNotIn("export_hidden_states", fields)
        field = fields["capture_hidden_states"]
        self.assertEqual(fields["logits_index"].number, 78)
        self.assertEqual(fields["logits_index"].message_type.full_name, "google.protobuf.Int32Value")
        self.assertEqual(fields["top_logprobs"].number, 79)
        self.assertEqual(fields["top_logprobs"].type, FieldDescriptor.TYPE_UINT32)
        self.assertEqual(fields["return_logprobs"].number, 80)
        self.assertEqual(field.number, 82)
        self.assertEqual(field.type, FieldDescriptor.TYPE_BOOL)
        self.assertFalse(GenerateConfigPB().capture_hidden_states)
        self.assertEqual(
            GenerateConfigPB(capture_hidden_states=True).SerializeToString(),
            b"\x90\x05\x01",
        )
        for max_new_tokens, top_logprobs in ((0, 0), (7, 5)):
            for enabled in (False, True):
                with self.subTest(max_new_tokens=max_new_tokens, enabled=enabled):
                    config = GenerateConfigPB(
                        max_new_tokens=max_new_tokens,
                        prefill_only=max_new_tokens == 0,
                        capture_hidden_states=enabled,
                        top_logprobs=top_logprobs,
                    )
                    config.logits_index.value = 0
                    parsed = GenerateConfigPB.FromString(config.SerializeToString())
                    self.assertTrue(parsed.HasField("logits_index"))
                    self.assertEqual(parsed.logits_index.value, 0)
                    self.assertEqual(parsed.capture_hidden_states, enabled)
                    self.assertEqual(parsed.top_logprobs, top_logprobs)
                    self.assertEqual(parsed.max_new_tokens, max_new_tokens)
                    self.assertEqual(parsed.prefill_only, max_new_tokens == 0)
                    self.assertFalse(parsed.return_hidden_states)
                    self.assertFalse(parsed.return_all_hidden_states)

    def test_prefill_only_disambiguates_plain_max_new_tokens_wire_zero(self):
        max_new_tokens = GenerateConfigPB.DESCRIPTOR.fields_by_name["max_new_tokens"]
        self.assertEqual(max_new_tokens.number, 1)
        self.assertEqual(max_new_tokens.type, FieldDescriptor.TYPE_INT32)
        self.assertFalse(max_new_tokens.has_presence)

        prefill_only = GenerateConfigPB.DESCRIPTOR.fields_by_name["prefill_only"]
        self.assertEqual(prefill_only.number, 76)
        self.assertEqual(prefill_only.type, FieldDescriptor.TYPE_BOOL)

        bare_zero = GenerateConfigPB(max_new_tokens=0).SerializeToString()
        self.assertEqual(bare_zero, b"")
        parsed_bare_zero = GenerateConfigPB.FromString(bare_zero)
        self.assertEqual(parsed_bare_zero.max_new_tokens, 0)
        self.assertFalse(parsed_bare_zero.prefill_only)

        flagged_zero = GenerateConfigPB(
            max_new_tokens=0, prefill_only=True
        ).SerializeToString()
        self.assertEqual(flagged_zero, b"\xe0\x04\x01")
        parsed_flagged_zero = GenerateConfigPB.FromString(flagged_zero)
        self.assertEqual(parsed_flagged_zero.max_new_tokens, 0)
        self.assertTrue(parsed_flagged_zero.prefill_only)


if __name__ == "__main__":
    unittest.main()

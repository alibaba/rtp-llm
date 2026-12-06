"""Whole-window correctness for both LINEAR replay recurrences."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from rtp_llm.models_py.triton_kernels import linear_replay as replay_module
from rtp_llm.models_py.triton_kernels.causal_conv1d import causal_conv1d_update
from rtp_llm.models_py.triton_kernels.fla.fused_recurrent import (
    fused_recurrent_gated_delta_rule,
)
from rtp_llm.models_py.triton_kernels.fla.gdn_gating import fused_gdn_gating
from rtp_llm.models_py.triton_kernels.kimi_kda import fused_recurrent_kda
from rtp_llm.models_py.triton_kernels.linear_replay import (
    LinearReplay,
    linear_serial_replay,
)


class LinearReplayInputContractTest(unittest.TestCase):
    def test_pitched_group_views_and_explicit_group_id_without_gpu(self):
        with FakeTensorMode():

            def empty(shape, dtype=torch.float32):
                return torch.empty(shape, device="cuda:0", dtype=dtype)

            batch, steps, heads, value_heads, dim = 2, 4, 2, 4, 128
            channels = (2 * heads + value_heads) * dim
            cache = SimpleNamespace(
                k=empty((8, steps, heads, dim)),
                u=empty((8, steps, value_heads, dim)),
                g=empty((8, steps, value_heads, 1)),
                conv_inputs=empty((8, steps, channels), torch.bfloat16),
            )
            inputs = SimpleNamespace(
                slot_ids=empty((batch,), torch.int32),
                prev_accept_lengths=empty((batch,), torch.int32),
                history_valid_lengths=empty((batch,), torch.int32),
                history_log_banks=empty((batch,), torch.int32),
                init_kinds=empty((batch,), torch.int32),
                state_read_block_ids=empty((3, batch + 2), torch.int32)[:, :batch],
                active_block_ids=empty((3, batch + 2), torch.int32)[:, :batch],
            )
            packed = empty((batch * steps, channels + 3), torch.bfloat16)
            q = packed[:, : heads * dim]
            k = packed[:, heads * dim : 2 * heads * dim]
            v = packed[:, 2 * heads * dim : channels]
            args = (
                q,
                k,
                v,
                empty((batch * steps, value_heads), torch.bfloat16),
                empty((batch * steps, value_heads), torch.bfloat16),
                empty((channels, 4), torch.bfloat16),
                empty((value_heads,)),
                empty((value_heads,)),
                empty((16, value_heads, dim, dim)),
                empty((16, 3, channels), torch.bfloat16),
                cache,
                inputs,
            )
            with patch.object(
                replay_module, "_rebuild_state_kernel"
            ) as rebuild, patch.object(
                replay_module, "_replay_conv_kernel"
            ) as conv, patch.object(
                replay_module, "_serial_verify_kernel"
            ) as verify:
                output = linear_serial_replay(*args, group_id=2, vector_gate=False)
            self.assertEqual(output.shape, (batch * steps, value_heads, dim))
            rebuild.__getitem__.return_value.assert_called_once()
            conv.__getitem__.return_value.assert_called_once()
            verify.__getitem__.return_value.assert_called_once()
            banked_cache = SimpleNamespace(
                k=empty((16, steps, heads, dim)),
                u=empty((8, steps, value_heads, dim)),
                g=empty((16, steps, value_heads, 1)),
                conv_inputs=empty((8, steps, channels), torch.bfloat16),
            )
            with patch.object(
                replay_module, "_rebuild_state_kernel"
            ) as rebuild, patch.object(
                replay_module, "_replay_conv_kernel"
            ) as conv, patch.object(
                replay_module, "_serial_verify_kernel"
            ) as verify:
                banked_output = linear_serial_replay(
                    *args[:10], banked_cache, inputs, group_id=2, vector_gate=False
                )
            self.assertEqual(banked_output.shape, (batch * steps, value_heads, dim))
            rebuild.__getitem__.assert_not_called()
            conv.__getitem__.return_value.assert_called_once()
            verify.__getitem__.return_value.assert_called_once()
            with self.assertRaisesRegex(ValueError, "cache group"):
                linear_serial_replay(*args, group_id=3, vector_gate=False)
            short_cache = SimpleNamespace(
                **{
                    name: tensor[:, : steps - 1].contiguous()
                    for name, tensor in vars(cache).items()
                }
            )
            with self.assertRaisesRegex(ValueError, "capacity"):
                linear_serial_replay(
                    *args[:10], short_cache, inputs, group_id=2, vector_gate=False
                )

            attention = SimpleNamespace(
                conv_weights=args[5],
                alog=args[6],
                dt_bias=args[7],
                _get_ssm_states=lambda _: args[8],
                _get_conv_states=lambda _: args[9],
            )
            layer = SimpleNamespace(
                kv_cache_base=empty((16, 1)), linear_replay=cache, group_id=2
            )
            bound = LinearReplay.bind(None, attention, layer, vector_gate=False)
            with patch.object(
                replay_module,
                "_require_tensor",
                side_effect=AssertionError("revalidated"),
            ):
                self.assertIs(
                    LinearReplay.bind(bound, attention, layer, vector_gate=False), bound
                )
            layer.kv_cache_base = empty((16, 1))
            self.assertIsNot(
                LinearReplay.bind(bound, attention, layer, vector_gate=False), bound
            )
            with patch.object(replay_module, "_rebuild_state_kernel"), patch.object(
                replay_module, "_replay_conv_kernel"
            ), patch.object(replay_module, "_serial_verify_kernel"):
                output = bound(packed[:, :channels], args[3], args[4], inputs)
                self.assertEqual(output.shape, (batch * steps, value_heads, dim))
                inputs.slot_ids = empty((batch,), torch.int64)
                with self.assertRaisesRegex(ValueError, "slot_ids"):
                    bound(packed[:, :channels], args[3], args[4], inputs)


class LinearReplayTest(unittest.TestCase):
    def setUp(self):
        if not torch.version.cuda or not torch.cuda.is_available():
            self.skipTest("CUDA is required")
        torch.manual_seed(1234)

    def _case(
        self, vector_gate, steps=4, width=4, key_dim=128, value_dim=128, *, banked=False
    ):
        batch, heads, value_heads = 5, 2, 2 if vector_gate else 4
        channels = 2 * heads * key_dim + value_heads * value_dim
        gate_dim = key_dim if vector_gate else 1
        slots, blocks = batch + 1, 3 * batch + 1

        def zeros(shape, dtype=torch.float32):
            return torch.zeros(shape, dtype=dtype, device="cuda")

        cache = SimpleNamespace(
            group_id=1,
            k=zeros((slots * (2 if banked else 1), steps, heads, key_dim)),
            u=zeros((slots, steps, value_heads, value_dim)),
            g=zeros((slots * (2 if banked else 1), steps, value_heads, gate_dim)),
            conv_inputs=zeros((slots, steps, channels), torch.bfloat16),
        )
        inputs = SimpleNamespace(
            slot_ids=torch.tensor([4, 1, 3, 2, -1], device="cuda", dtype=torch.int32),
            prev_accept_lengths=zeros((batch,), torch.int32),
            history_valid_lengths=zeros((batch,), torch.int32),
            history_log_banks=zeros((batch,), torch.int32),
            init_kinds=torch.ones(batch, device="cuda", dtype=torch.int32),
            state_read_block_ids=zeros((2, batch + 3), torch.int32)[:, :batch],
            active_block_ids=zeros((2, batch + 3), torch.int32)[:, :batch],
        )
        inputs.state_read_block_ids[1] = torch.arange(1, batch + 1, device="cuda")
        inputs.active_block_ids[1] = torch.arange(
            batch + 1, 2 * batch + 1, device="cuda"
        )
        # The cache layout used by both LINEAR model descriptors is [value, key].
        ssm = torch.randn(blocks, value_heads, value_dim, key_dim, device="cuda") * 0.1
        conv = torch.randn(
            blocks, width - 1, channels, device="cuda", dtype=torch.bfloat16
        )
        weights = (
            torch.randn(channels, width, device="cuda", dtype=torch.bfloat16) * 0.2
        )
        alog = torch.randn(value_heads, device="cuda") * 0.1
        bias = torch.randn(value_heads * gate_dim, device="cuda") * 0.1
        return (
            batch,
            heads,
            value_heads,
            channels,
            cache,
            inputs,
            ssm,
            conv,
            weights,
            alog,
            bias,
        )

    def _reference(
        self,
        raw,
        a,
        b,
        weights,
        alog,
        bias,
        state,
        history,
        heads,
        value_heads,
        key_dim,
        value_dim,
        vector_gate,
        lower_bound,
    ):
        batch, steps, _ = raw.shape
        outputs, states, histories = [], [], []
        for t in range(steps):
            window = torch.cat((history, raw[:, t : t + 1]), dim=1)
            # Match the production convolution's product rounding before
            # accumulation, rather than promoting both operands first.
            products = (window * weights.T.unsqueeze(0)).float()
            convolved = torch.zeros_like(products[:, 0])
            for tap in range(weights.shape[1]):
                convolved = convolved + products[:, tap]
            convolved = convolved / (1 + torch.exp(-convolved))
            convolved = convolved.to(raw.dtype).float()
            q, k, v = torch.split(
                convolved,
                [heads * key_dim, heads * key_dim, value_heads * value_dim],
                dim=-1,
            )
            k_raw = k.reshape(batch, heads, key_dim)
            q_raw = convolved[:, : heads * key_dim].reshape(batch, heads, key_dim)
            q = q_raw / torch.sqrt((q_raw * q_raw).sum(-1, keepdim=True) + 1e-6)
            k = k_raw / torch.sqrt((k_raw * k_raw).sum(-1, keepdim=True) + 1e-6)
            q = q.repeat_interleave(value_heads // heads, dim=1) * key_dim**-0.5
            k = k.repeat_interleave(value_heads // heads, dim=1)
            v = v.reshape(batch, value_heads, value_dim)
            if vector_gate:
                x = a[:, t].reshape(batch, value_heads, key_dim).float() + bias.reshape(
                    value_heads, key_dim
                )
                gate = lower_bound * torch.sigmoid(torch.exp(alog)[None, :, None] * x)
                state = state * torch.exp(gate).unsqueeze(-2)
                beta = torch.sigmoid(b[:, t].float())
            else:
                x = a[:, t].float() + bias
                gate = -torch.exp(alog) * F.softplus(x)
                state = state * torch.exp(gate)[:, :, None, None]
                beta = torch.sigmoid(b[:, t].float()).to(b.dtype).float()
            u = (v - (state * k.unsqueeze(-2)).sum(-1)) * beta.unsqueeze(-1)
            state = state + u.unsqueeze(-1) * k.unsqueeze(-2)
            outputs.append((state * q.unsqueeze(-2)).sum(-1).to(raw.dtype))
            history = window[:, 1:]
            states.append(state.clone())
            histories.append(history.clone())
        return torch.stack(outputs, 1), states, histories

    def _run_rounds(
        self,
        vector_gate,
        steps,
        width,
        key_dim,
        value_dim,
        *,
        use_cuda_graph=False,
        banked=False,
    ):
        # The K3 checkpoint uses -5.0; Qwen's scalar gate has no lower bound.
        lower_bound = -5.0 if vector_gate else None
        (
            batch,
            heads,
            value_heads,
            channels,
            cache,
            inputs,
            ssm,
            conv,
            weights,
            alog,
            bias,
        ) = self._case(vector_gate, steps, width, key_dim, value_dim, banked=banked)
        replay = LinearReplay(
            weights,
            alog,
            bias,
            ssm,
            conv,
            cache,
            group_id=1,
            vector_gate=vector_gate,
            state_v_first=not vector_gate,
            lower_bound=lower_bound,
        )

        def value_key(state):
            return state.transpose(-1, -2) if vector_gate else state

        reference_state = value_key(ssm[inputs.state_read_block_ids[1].long()]).clone()
        reference_conv = conv[inputs.state_read_block_ids[1].long()].clone()
        replay_state = reference_state.clone()
        prefilled_state = reference_state[0].clone()
        prefilled_conv = reference_conv[0].clone()
        previous_records = None
        previous_states = previous_histories = None
        graph = graph_output = None
        graph_raw = graph_a = graph_b = None
        graph_addresses = None
        # The banked path also consumes the mixed-bank cold-start outputs.
        for round_id in range(5 if banked else 4):
            if round_id == 2:
                order = torch.tensor([2, 0, 3, 1, 4], device="cuda")
                previous_states = [state[order] for state in previous_states]
                previous_histories = [history[order] for history in previous_histories]
                replay_state = replay_state[order]
                inputs.slot_ids.copy_(inputs.slot_ids[order])
                inputs.active_block_ids.copy_(inputs.active_block_ids[:, order])
                inputs.history_log_banks.copy_(inputs.history_log_banks[order])
            if round_id:
                if banked:
                    inputs.history_log_banks.bitwise_xor_(1)
                accepted = [
                    min(i + 1, steps) if round_id == 1 else max(1, steps - i)
                    for i in range(batch)
                ]
                reference_state = torch.stack(
                    [previous_states[a - 1][i] for i, a in enumerate(accepted)]
                )
                reference_conv = torch.stack(
                    [previous_histories[a - 1][i] for i, a in enumerate(accepted)]
                )
                inputs.prev_accept_lengths.copy_(
                    torch.tensor(accepted, device="cuda", dtype=torch.int32)
                )
                inputs.history_valid_lengths.fill_(steps)
                inputs.init_kinds.zero_()
                inputs.state_read_block_ids.copy_(inputs.active_block_ids)
                if round_id == 1:
                    inputs.active_block_ids[1] += batch
                if round_id == 3:
                    # Reuse occupied record slots for new requests. Their old
                    # records must be ignored for both empty and prefilled starts.
                    inputs.init_kinds[:2] = torch.tensor(
                        [2, 1], device="cuda", dtype=torch.int32
                    )
                    inputs.prev_accept_lengths[:2].zero_()
                    inputs.history_valid_lengths[:2].zero_()
                    inputs.history_log_banks[:2].zero_()
                    inputs.state_read_block_ids[1, 0] = -1
                    inputs.state_read_block_ids[1, 1] = 1
                    reference_state[0].zero_()
                    reference_conv[0].zero_()
                    reference_state[1].copy_(prefilled_state)
                    reference_conv[1].copy_(prefilled_conv)
                    replay_state[0].zero_()
                    replay_state[1].copy_(prefilled_state)
                # Replay consumes the producer's rounded records. Keep this
                # checkpoint oracle independent of the Torch verify reference,
                # whose SiLU/BF16 rounding may differ from the producer.
                slots = inputs.slot_ids.clamp_min(0).long()
                kg_rows = slots + (
                    inputs.history_log_banks * cache.u.shape[0] if banked else 0
                )
                old_k = previous_records[0][kg_rows]
                old_u = previous_records[1][slots]
                old_g = previous_records[2][kg_rows]
                for t in range(steps):
                    key = old_k[:, t].repeat_interleave(value_heads // heads, dim=1)
                    updated = replay_state * torch.exp(old_g[:, t]).unsqueeze(-2)
                    updated = updated + old_u[:, t].unsqueeze(-1) * key.unsqueeze(-2)
                    replay_state = torch.where(
                        (inputs.prev_accept_lengths > t)[:, None, None, None],
                        updated,
                        replay_state,
                    )
            raw = torch.randn(
                batch, steps, channels + 7, dtype=torch.bfloat16, device="cuda"
            )[:, :, :channels]
            gate_dim = key_dim if vector_gate else 1
            a = torch.randn(
                batch,
                steps,
                value_heads * gate_dim,
                device="cuda",
                dtype=torch.bfloat16,
            )
            b = torch.randn(
                batch, steps, value_heads, device="cuda", dtype=torch.bfloat16
            )
            if use_cuda_graph:
                if graph_raw is None:
                    graph_raw, graph_a, graph_b = raw, a, b
                else:
                    graph_raw.copy_(raw)
                    graph_a.copy_(a)
                    graph_b.copy_(b)
                raw, a, b = graph_raw, graph_a, graph_b
                addresses = tuple(
                    tensor.data_ptr()
                    for tensor in (raw, a, b, ssm, conv, *vars(inputs).values())
                )
                if graph_addresses is None:
                    graph_addresses = addresses
                self.assertEqual(addresses, graph_addresses)
            # Retain strided projected views, as Qwen's qkvz projection does.
            q, k, v = torch.split(
                raw.reshape(batch * steps, channels),
                [heads * key_dim, heads * key_dim, value_heads * value_dim],
                dim=-1,
            )
            expected, previous_states, previous_histories = self._reference(
                raw,
                a,
                b,
                weights,
                alog,
                bias,
                reference_state,
                reference_conv,
                heads,
                value_heads,
                key_dim,
                value_dim,
                vector_gate,
                lower_bound,
            )

            def run_replay():
                output = replay.projected(
                    q,
                    k,
                    v,
                    a.flatten(0, 1),
                    b.flatten(0, 1),
                    replay_inputs=inputs,
                )
                return output

            if banked:
                read_rows = (
                    inputs.slot_ids[:-1].long()
                    + inputs.history_log_banks[:-1] * cache.u.shape[0]
                )
                preserved_k = cache.k[read_rows].clone()
                preserved_g = cache.g[read_rows].clone()

            if use_cuda_graph:
                if graph is None:
                    # Warmup/capture must not consume the first real window.
                    slots = inputs.slot_ids.clone()
                    inputs.slot_ids.fill_(-1)
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        run_replay()
                    torch.cuda.current_stream().wait_stream(stream)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        graph_output = run_replay()
                    torch.cuda.current_stream().wait_stream(stream)
                    inputs.slot_ids.copy_(slots)
                graph.replay()
                actual = graph_output
            else:
                actual = run_replay()
            actual = actual.reshape(batch, steps, value_heads, value_dim)
            torch.testing.assert_close(
                actual[:-1], expected[:-1], rtol=0.02, atol=0.005
            )
            torch.testing.assert_close(
                actual[-1], torch.zeros_like(actual[-1]), rtol=0, atol=0
            )
            destination = inputs.active_block_ids[1, :-1].long()
            torch.testing.assert_close(
                value_key(ssm[destination]),
                replay_state[:-1],
                rtol=2e-4,
                atol=2e-5,
                msg=f"replay checkpoint round={round_id}, vector_gate={vector_gate}",
            )
            torch.testing.assert_close(
                conv[destination], reference_conv[:-1], rtol=0, atol=0
            )
            if banked:
                torch.testing.assert_close(
                    cache.k[read_rows], preserved_k, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    cache.g[read_rows], preserved_g, rtol=0, atol=0
                )
                for tensor in (cache.k, cache.g):
                    self.assertEqual(
                        torch.count_nonzero(tensor[[0, cache.u.shape[0]]]).item(), 0
                    )
            # The next verify overwrites these slots; snapshot before that use.
            previous_records = tuple(
                getattr(cache, name).clone() for name in ("k", "u", "g")
            )

    def test_kda_all_accept_lengths_cross_page_and_in_place(self):
        self._run_rounds(True, 4, 4, 128, 128, banked=True)

    def test_qwen_verify_matches_production_decode_operators(self):
        for banked in (False, True):
            with self.subTest(banked=banked):
                self._check_qwen_verify_matches_production(banked=banked)

    def _check_qwen_verify_matches_production(self, *, banked: bool):
        steps = 5
        for state_dtype in (torch.float32, torch.bfloat16, torch.float16):
            for weight_dtype in (torch.float32, torch.bfloat16):
                with self.subTest(state=state_dtype, weight=weight_dtype):
                    (
                        batch,
                        heads,
                        value_heads,
                        channels,
                        cache,
                        inputs,
                        ssm,
                        conv,
                        weights,
                        alog,
                        bias,
                    ) = self._case(False, steps=steps, banked=banked)
                    inputs.slot_ids[-1] = 5
                    ssm = ssm.to(state_dtype)
                    weights = weights.to(weight_dtype)
                    source = inputs.state_read_block_ids[1].long()
                    blocks = batch * (steps + 1) + 1
                    reference_conv = conv.new_zeros((blocks, *conv.shape[1:]))
                    reference_ssm = ssm.new_zeros((blocks, *ssm.shape[1:]))
                    reference_conv[source] = conv[source]
                    reference_ssm[source] = ssm[source]
                    block_map = torch.cat(
                        (
                            source[:, None],
                            torch.arange(batch + 1, blocks, device="cuda").reshape(
                                batch, steps
                            ),
                        ),
                        dim=1,
                    ).to(torch.int32)
                    lengths = torch.full((batch,), 2, device="cuda", dtype=torch.int32)
                    raw = torch.randn(
                        batch, steps, channels, device="cuda", dtype=torch.bfloat16
                    )
                    a = torch.randn(
                        batch * steps,
                        value_heads,
                        device="cuda",
                        dtype=torch.bfloat16,
                    )
                    b = torch.randn_like(a)
                    convolved = causal_conv1d_update(
                        raw.transpose(1, 2),
                        reference_conv.transpose(1, 2),
                        weights,
                        activation="silu",
                        block_map=block_map,
                        sequence_lengths=lengths,
                        seq_size_per_block=2048,
                    ).transpose(1, 2)
                    sizes = [heads * 128, heads * 128, value_heads * 128]
                    q_ref, k_ref, v_ref = torch.split(convolved, sizes, dim=-1)
                    g, beta = fused_gdn_gating(alog, a, b, bias)
                    expected, _ = fused_recurrent_gated_delta_rule(
                        q=q_ref.reshape(batch, steps, heads, 128),
                        k=k_ref.reshape(batch, steps, heads, 128),
                        v=v_ref.reshape(batch, steps, value_heads, 128),
                        g=g.reshape(batch, steps, value_heads),
                        beta=beta.reshape(batch, steps, value_heads),
                        initial_state=reference_ssm,
                        inplace_final_state=True,
                        block_map=block_map,
                        sequence_lengths=lengths,
                        seq_size_per_block=2048,
                        use_qk_l2norm_in_kernel=True,
                    )
                    q, k, v = torch.split(
                        raw.reshape(batch * steps, channels), sizes, dim=-1
                    )

                    def run_replay():
                        return linear_serial_replay(
                            q,
                            k,
                            v,
                            a,
                            b,
                            weights,
                            alog,
                            bias,
                            ssm,
                            conv,
                            cache,
                            inputs,
                            group_id=1,
                            vector_gate=False,
                        )

                    actual = run_replay()
                    torch.testing.assert_close(
                        actual.reshape_as(expected), expected, rtol=0, atol=0
                    )
                    # Capture without consuming a real window, then exercise
                    # the same graph with changing accepted-prefix metadata.
                    slots = inputs.slot_ids.clone()
                    inputs.slot_ids.fill_(-1)
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        run_replay()
                    torch.cuda.current_stream().wait_stream(stream)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        graph_output = run_replay()
                    torch.cuda.current_stream().wait_stream(stream)
                    inputs.slot_ids.copy_(slots)
                    graph.replay()
                    torch.testing.assert_close(
                        graph_output.reshape_as(expected), expected, rtol=0, atol=0
                    )
                    snapshots = {
                        name: tensor.clone()
                        for name, tensor in vars(cache).items()
                        if isinstance(tensor, torch.Tensor)
                    }
                    anchors = inputs.active_block_ids[1].clone()
                    destination = torch.arange(
                        2 * batch + 1,
                        3 * batch + 1,
                        device="cuda",
                        dtype=torch.int32,
                    )
                    inputs.state_read_block_ids[1].copy_(anchors)
                    inputs.active_block_ids[1].copy_(destination)
                    inputs.history_valid_lengths.fill_(steps)
                    if banked:
                        inputs.history_log_banks.fill_(1)
                    inputs.init_kinds.zero_()
                    for accepted in range(1, steps + 1):
                        inputs.prev_accept_lengths.fill_(accepted)
                        for use_graph in (False, True):
                            for name, tensor in snapshots.items():
                                getattr(cache, name).copy_(tensor)
                            if use_graph:
                                graph.replay()
                            else:
                                run_replay()
                            checkpoint = block_map[:, accepted - 1].long()
                            torch.testing.assert_close(
                                ssm[destination.long()],
                                reference_ssm[checkpoint],
                                rtol=0,
                                atol=0,
                            )
                            torch.testing.assert_close(
                                conv[destination.long()],
                                reference_conv[checkpoint],
                                rtol=0,
                                atol=0,
                            )

    def test_kda_verify_matches_production_decode_operators(self):
        for state_dtype in (torch.float32, torch.bfloat16, torch.float16):
            with self.subTest(state=state_dtype):
                self._check_kda_verify_matches_production(state_dtype)

    def _check_kda_verify_matches_production(self, state_dtype):
        # The synthetic reference above must also agree with the operators
        # Kimi Linear calls, including its physical recurrent-state layout.
        (
            batch,
            heads,
            value_heads,
            channels,
            cache,
            inputs,
            ssm,
            conv,
            weights,
            alog,
            bias,
        ) = self._case(True, steps=4, banked=True)
        ssm = ssm.to(state_dtype)
        inputs.slot_ids[-1] = 5
        source = inputs.state_read_block_ids[1].long()
        destination = inputs.active_block_ids[1].long()
        raw = torch.randn(batch, 4, channels, device="cuda", dtype=torch.bfloat16)
        gate = torch.randn(
            batch, 4, value_heads, 128, device="cuda", dtype=torch.bfloat16
        )
        beta = torch.randn(batch, 4, value_heads, device="cuda", dtype=torch.bfloat16)

        # Production decode operators require a block map. Give every verify
        # token a separate page so their final cached state is unambiguous.
        reference_blocks = batch * 5 + 1
        reference_conv = torch.zeros(
            reference_blocks, 3, channels, device="cuda", dtype=torch.bfloat16
        )
        reference_state = torch.zeros(
            reference_blocks, value_heads, 128, 128, device="cuda", dtype=state_dtype
        )
        reference_conv[source] = conv[source]
        reference_state[source] = ssm[source]
        block_map = torch.cat(
            (
                source[:, None],
                torch.arange(batch + 1, reference_blocks, device="cuda").reshape(
                    batch, 4
                ),
            ),
            dim=1,
        ).to(torch.int32)
        sequence_lengths = torch.full((batch,), 2, device="cuda", dtype=torch.int32)
        convolved = causal_conv1d_update(
            raw.transpose(1, 2),
            reference_conv.transpose(1, 2),
            weights,
            activation="silu",
            block_map=block_map,
            sequence_lengths=sequence_lengths,
            seq_size_per_block=1,
        )
        q_ref, k_ref, v_ref = torch.split(
            convolved.transpose(1, 2).reshape(batch, 4, channels),
            [heads * 128, heads * 128, value_heads * 128],
            dim=-1,
        )
        expected, _ = fused_recurrent_kda(
            q=q_ref.reshape(batch, 4, heads, 128).contiguous(),
            k=k_ref.reshape(batch, 4, heads, 128).contiguous(),
            v=v_ref.reshape(batch, 4, value_heads, 128).contiguous(),
            g=gate,
            beta=beta.float().sigmoid(),
            initial_state=reference_state,
            A_log=alog,
            dt_bias=bias,
            inplace_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            block_map=block_map,
            sequence_lengths=sequence_lengths,
            seq_size_per_block=1,
        )

        q, k, v = torch.split(
            raw.reshape(batch * 4, channels),
            [heads * 128, heads * 128, value_heads * 128],
            dim=-1,
        )
        actual = linear_serial_replay(
            q,
            k,
            v,
            gate.reshape(batch * 4, value_heads * 128),
            beta.reshape(batch * 4, value_heads),
            weights,
            alog,
            bias,
            ssm,
            conv,
            cache,
            inputs,
            group_id=1,
            vector_gate=True,
            state_v_first=False,
        )
        torch.testing.assert_close(
            conv[destination],
            conv[source],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            ssm[destination],
            ssm[source],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            actual.reshape(batch, 4, value_heads, 128),
            expected,
            rtol=0.03,
            atol=0.005,
        )

    def test_qwen_grouped_heads_and_scalar_gate(self):
        self._run_rounds(False, 4, 4, 128, 128)

    def test_qwen_banked_fused_multiround(self):
        self._run_rounds(False, 4, 4, 128, 128, banked=True)

    def test_qwen_banked_fused_cuda_graph_multiround(self):
        self._run_rounds(False, 4, 4, 128, 128, use_cuda_graph=True, banked=True)

    def test_kda_cuda_graph_multiround_accept_and_slot_reordering(self):
        self._run_rounds(True, 4, 4, 128, 128, use_cuda_graph=True, banked=True)

    def test_kda_unbanked_fallback_multiround(self):
        self._run_rounds(True, 4, 4, 128, 128)

    def test_kda_unbanked_fallback_cuda_graph(self):
        self._run_rounds(True, 4, 4, 128, 128, use_cuda_graph=True)

    def test_qwen_cuda_graph_multiround_accept_and_slot_reordering(self):
        self._run_rounds(False, 4, 4, 128, 128, use_cuda_graph=True)

    def test_qwen_variable_verify_and_conv_width(self):
        for steps, width in ((1, 2), (2, 3), (6, 4)):
            with self.subTest(steps=steps, width=width):
                self._run_rounds(False, steps, width, 64, 96)

    def test_cold_empty_prefix_and_cuda_graph(self):
        (
            batch,
            heads,
            value_heads,
            channels,
            cache,
            inputs,
            ssm,
            conv,
            weights,
            alog,
            bias,
        ) = self._case(False, steps=2)
        inputs.init_kinds.fill_(2)
        inputs.state_read_block_ids.fill_(-1)
        qkv = torch.randn(batch * 2, channels, device="cuda", dtype=torch.bfloat16)
        q, k, v = torch.split(
            qkv, [heads * 128, heads * 128, value_heads * 128], dim=-1
        )
        gate = torch.randn(batch * 2, value_heads, device="cuda", dtype=torch.bfloat16)

        def run():
            return linear_serial_replay(
                q,
                k,
                v,
                gate,
                gate,
                weights,
                alog,
                bias,
                ssm,
                conv,
                cache,
                inputs,
                group_id=1,
                vector_gate=False,
            )

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            expected = run()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = run()
        for _ in range(2):
            graph.replay()
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            ssm[inputs.active_block_ids[1, :-1].long()],
            torch.zeros_like(ssm[1:batch]),
            rtol=0,
            atol=0,
        )


if __name__ == "__main__":
    unittest.main()

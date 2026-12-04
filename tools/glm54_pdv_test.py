import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

from tools.glm54_pdv import (
    ROLES,
    devices_for_roles,
    main,
    plan,
    reserved_ports,
    role_configs,
    run,
)


def flags(config):
    result = dict(zip(config.args[::2], config.args[1::2]))
    assert len(result) * 2 == len(config.args)
    return result


class Glm54PdvProfileTest(unittest.TestCase):
    def setUp(self):
        self.configs = role_configs("/checkpoint with spaces", frontend_concurrency=1)
        self.ports = dict(zip(ROLES, (19080, 19480, 19680, 21280)))

    def test_deepgemm_is_the_default_for_every_role(self):
        for config in self.configs.values():
            self.assertEqual(config.env["GLM54_SOURCE_FP32_LINEAR"], "0")

    def test_cli_gemm_selection_and_bf16_conflict(self):
        argv = ["glm54_pdv", "--checkpoint", "/mock", "--prefill-devices", "0,1,2,3",
                "--decode-devices", "4,5,6,7", "--dry-run"]
        for extra, expected in (([], "0"), (["--bf16-onload"], "0"),
                                (["--source-fp32-linear"], "1")):
            with self.subTest(extra=extra), patch("sys.argv", argv + extra), patch("sys.stdout", new_callable=io.StringIO) as output:
                self.assertEqual(main(), 0)
                deployment = json.loads(output.getvalue())
                for role in deployment["roles"].values():
                    self.assertEqual(role["env"]["GLM54_SOURCE_FP32_LINEAR"], expected)
        with patch("sys.argv", argv + ["--source-fp32-linear", "--bf16-onload"]), patch("sys.stderr", new_callable=io.StringIO) as error:
            with self.assertRaises(SystemExit) as raised:
                main()
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("requires an offline FP8 checkpoint", error.getvalue())

    def test_vit_transport_is_explicit_and_shared_across_roles(self):
        for mode in ("grpc", "rdma"):
            configs = role_configs("/model", mm_transport_mode=mode)
            for role in ROLES:
                self.assertEqual(flags(configs[role])["--mm_transport_mode"], mode)
            # ViT transport must not silently alter the independent KV link.
            for role in ("prefill", "decode"):
                self.assertEqual(flags(configs[role])["--cache_store_rdma_mode"], "0")
        with self.assertRaises(ValueError):
            role_configs("/model", mm_transport_mode="auto")

    def test_formal_p_d_and_graph_args(self):
        p = flags(self.configs["prefill"])
        d = flags(self.configs["decode"])
        f = flags(self.configs["frontend"])
        self.assertEqual(
            (p["--tp_size"], p["--dp_size"], p["--cp_rotate_method"]),
            ("4", "1", "ALL_GATHER"),
        )
        self.assertEqual(
            (d["--tp_size"], d["--dp_size"], d["--cp_rotate_method"]),
            ("1", "4", "PREFILL_CP"),
        )
        self.assertEqual((p["--reuse_cache"], d["--reuse_cache"]), ("1", "0"))
        self.assertEqual(
            (p["--enable_cuda_graph"], d["--enable_cuda_graph"]), ("0", "1")
        )
        self.assertEqual(p["--memory_cache_size_mb"], "8192")
        self.assertEqual(p["--dsa_prefill_layout"], "0")
        self.assertEqual(f["--concurrency_limit"], "1")
        self.assertEqual(d["--decode_capture_config"], "1,2,3,4,5,6,7,8")
        for backend in (p, d):
            self.assertEqual(backend["--ep_size"], "4")
            self.assertEqual(backend["--gen_num_per_cycle"], "5")
            self.assertEqual(backend["--sp_type"], "mtp")
            self.assertEqual(backend["--sp_checkpoint_path"], "/checkpoint with spaces")
            self.assertEqual(backend["--max_generate_batch_size"], "8")
            self.assertEqual(backend["--moe_strategy"], "mega_moe_fp8")
            self.assertEqual(backend["--prefill_cp_kv_cache_sharded"], "1")
            self.assertEqual(backend["--fp8_kv_cache"], "1")
        for key in (
            "RTP_LLM_GLM5_CMP",
            "RTP_LLM_STREAM_ASYNC",
            "RTP_LLM_DROP_BROAD_SYNC",
            "RTP_LLM_DEVICE_INPUT",
        ):
            self.assertEqual(self.configs["decode"].env[key], "1")
            self.assertEqual(self.configs["prefill"].env[key], "0")

    def test_smoke_overrides_only_weight_mode_and_fixture_capacity(self):
        formal = role_configs("/same", source_fp32_linear=True)
        mock = role_configs(
            "/same",
            max_seq_len=4096,
            prefill_chunk_size=256,
            gpu_kv_mb=4096,
            source_fp32_linear=False,
        )
        for role in ROLES:
            common = flags(formal[role])
            fixture = flags(mock[role])
            changes = {key for key in common if common[key] != fixture[key]}
            expected = {"--max_seq_len"}
            if role in ("prefill", "decode"):
                expected |= {"--prefill_chunk_size", "--kv_cache_mem_mb"}
            self.assertEqual(changes, expected)
            environment_changes = {
                key
                for key in formal[role].env
                if formal[role].env[key] != mock[role].env[key]
            }
            self.assertEqual(environment_changes, {"GLM54_SOURCE_FP32_LINEAR"})

    def test_uses_eight_gpus_and_keeps_role_routes_distinct(self):
        devices = devices_for_roles(("0", "1", "2", "3"), ("4", "5", "6", "7"))
        self.assertEqual(devices["vit"], ("7",))
        self.assertFalse(devices["frontend"])
        self.assertEqual(len({gpu for group in devices.values() for gpu in group}), 8)
        deployment = plan(
            self.configs, devices, self.ports, "/some/python", "127.0.0.1"
        )
        group = deployment["route"]["role_endpoints"][0]
        for role in ("prefill", "vit"):
            self.assertEqual(
                group[role + "_endpoint"]["address"], f"127.0.0.1:{self.ports[role]}"
            )
        self.assertEqual(
            group["decode_endpoint"]["address"],
            "127.0.0.1:19480,127.0.0.1:19489,127.0.0.1:19498,127.0.0.1:19507",
        )
        self.assertIn(
            "/checkpoint with spaces", deployment["roles"]["decode"]["command"]
        )

    def test_refuses_ambiguous_or_conflicting_resources(self):
        with self.assertRaisesRegex(ValueError, "disjoint"):
            devices_for_roles(("00", "1", "2", "3"), ("0", "5", "6", "7"))
        with self.assertRaisesRegex(ValueError, "may only share"):
            devices_for_roles(("0", "1", "2", "3"), ("4", "5", "6", "7"), "0")
        with self.assertRaisesRegex(ValueError, "UUIDs"):
            devices_for_roles(
                ("0", "1", "2", "3"),
                ("4", "5", "6", "7"),
                "GPU-550e8400-e29b-41d4-a716-446655440000",
            )
        with self.assertRaisesRegex(ValueError, "range overlaps"):
            reserved_ports(self.configs, {**self.ports, "decode": 19100})
        with self.assertRaisesRegex(ValueError, "CP stripe"):
            role_configs("/checkpoint", prefill_chunk_size=320)


class Glm54PdvStartupTest(unittest.TestCase):
    def run_profile(self, roles, *, vit_gpu="7", decode_exits=False):
        devices = devices_for_roles(("0", "1", "2", "3"), ("4", "5", "6", "7"), vit_gpu)
        ports = dict(zip(ROLES, (19080, 19480, 19680, 21280)))
        deployment = plan(
            role_configs("/checkpoint"), devices, ports, "python", "127.0.0.1"
        )
        launches = []
        stopped = set()

        def spawn(argv, **kwargs):
            role = argv[argv.index("--role_type") + 1].lower()
            launches.append(role)
            pid = 100 + len(launches)

            def poll():
                if pid in stopped or "vit" in launches:
                    return 0
                return 1 if decode_exits and role == "decode" else None

            return Mock(pid=pid, poll=Mock(side_effect=poll))

        def decode_health(_port):
            self.assertEqual(launches, ["prefill", "decode", "frontend"])
            return readiness.call_count == 2

        with (
            tempfile.TemporaryDirectory() as temp,
            patch("tools.glm54_pdv.subprocess.Popen", side_effect=spawn),
            patch(
                "tools.glm54_pdv.os.killpg", side_effect=lambda pid, _: stopped.add(pid)
            ),
            patch("tools.glm54_pdv.time.sleep"),
            patch(
                "tools.glm54_pdv.decode_healthy", side_effect=decode_health
            ) as readiness,
        ):
            run(Path(temp) / "job", deployment, roles, ())
            return launches, readiness.call_args_list

    def test_shared_vit_starts_only_after_decode_is_healthy(self):
        launches, probes = self.run_profile(ROLES)
        self.assertEqual(launches, ["prefill", "decode", "frontend", "vit"])
        self.assertEqual(probes, [call(19480), call(19480)])

    def test_decode_exit_does_not_start_shared_vit(self):
        launches, probes = self.run_profile(ROLES, decode_exits=True)
        self.assertEqual(launches, ["prefill", "decode", "frontend"])
        self.assertEqual(probes, [])

    def test_independent_vit_start_does_not_probe_decode(self):
        self.assertEqual(self.run_profile(("vit",)), (["vit"], []))
        self.assertEqual(self.run_profile(ROLES, vit_gpu="8"), (list(ROLES), []))


if __name__ == "__main__":
    unittest.main()

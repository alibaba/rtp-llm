"""Exercise the real parser and bindings without importing native device ops."""

import argparse
import ast
import contextlib
import io
import logging
import os
import pickle
import sys
import typing
import unittest
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch

from rtp_llm.config.dsv4_ppu_config import Dsv4PpuConfig
from rtp_llm.config.model_args import ModelArgs
from rtp_llm.server.server_args.dsv4_ppu_group_args import init_dsv4_ppu_group_args


def parser_class():
    # The parser classes themselves depend only on the standard library.
    # Load their actual definitions, excluding unrelated native group imports.
    source = Path(__file__).parents[1] / "server_args.py"
    tree = ast.parse(source.read_text())
    names = {"ConfigBinding", "EnvArgumentGroup", "EnvArgumentParser"}
    body = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name in names
    ]
    namespace = dict(vars(typing), argparse=argparse, logging=logging, os=os, sys=sys)
    exec(
        compile(ast.Module(body=body, type_ignores=[]), str(source), "exec"), namespace
    )
    return namespace["EnvArgumentParser"]


class Dsv4PpuArgsTest(unittest.TestCase):
    @staticmethod
    def parse(env=None, args=()):
        config = Dsv4PpuConfig()
        parser = parser_class()()
        parser.set_root_config(config)
        init_dsv4_ppu_group_args(parser, config)
        with patch.dict(os.environ, env or {}, clear=True):
            parser.parse_args(list(args))
        return config

    def test_unset_preserves_role_defaults(self):
        self.assertEqual(self.parse().execution_options(), {})

    def test_every_field_has_a_live_cli_env_binding(self):
        parser = parser_class()()
        config = Dsv4PpuConfig()
        parser.set_root_config(config)
        init_dsv4_ppu_group_args(parser, config)
        mappings = parser.get_env_mappings()
        for field in fields(config):
            with self.subTest(field=field.name):
                self.assertEqual(mappings[field.name], field.name.upper())
                action = parser._option_string_actions["--" + field.name]
                value = action.choices[-1] if action.choices else "1"
                cli = self.parse(args=["--" + field.name, value])
                env = self.parse({field.name.upper(): value})
                self.assertEqual(cli, env)
                self.assertEqual(getattr(cli, field.name), value)

    def test_cli_overrides_env_and_does_not_mutate_it(self):
        env = {
            "DSV4_CHUNK_TOKENS": "128",
            "DSV4_PPU_DECODE_ATTN_PROFILE": "large_ep_full",
        }
        config = self.parse(env, ["--dsv4_chunk_tokens=0"])
        self.assertEqual(config.dsv4_chunk_tokens, "0")
        self.assertEqual(config.dsv4_ppu_decode_attn_profile, "large_ep_full")
        self.assertEqual(env["DSV4_CHUNK_TOKENS"], "128")

    def test_invalid_env_and_cli_fail_before_model_construction(self):
        cases = {
            "DSV4_PPU_DECODE_ATTN_PROFILE": "large_ep",
            "DSV4_PPU_DECODE_MOE_BACKEND": "unknown",
            "DSV4_CHUNK_TOKENS": "-1",
        }
        for name, value in cases.items():
            with self.subTest(name=name), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    self.parse({name: value})
                with self.assertRaises(SystemExit):
                    self.parse(args=["--" + name.lower(), value])

    def test_only_three_runtime_options_remain(self):
        self.assertEqual(
            {field.name for field in fields(Dsv4PpuConfig)},
            {
                "dsv4_ppu_decode_attn_profile",
                "dsv4_ppu_decode_moe_backend",
                "dsv4_chunk_tokens",
            },
        )
        removed = {
            "DSV4_PPU_PREFIX_REUSE": "1",
            "DSV4_PPU_MTP_METADATA_GRAPH": "1",
            "DSV4_GATE_FP32": "1",
            "DSV4_PPU_HCA_SPLIT": "1",
            "DSV4_MOE_CHUNK_TOKENS": "32",
        }
        self.assertEqual(self.parse(removed).execution_options(), {})
        with contextlib.redirect_stderr(io.StringIO()):
            for name in removed:
                with self.subTest(name=name), self.assertRaises(SystemExit):
                    self.parse(args=["--" + name.lower(), "1"])
        self.assertEqual(self.parse({"DSV4_CHUNK_TOKENS": "0"}).dsv4_chunk_tokens, "0")

    def test_worker_pickle_and_instances_do_not_share_options(self):
        first = self.parse({"DSV4_CHUNK_TOKENS": "1"})
        second = self.parse({"DSV4_CHUNK_TOKENS": "0"})
        restored = pickle.loads(pickle.dumps(first))
        self.assertEqual(restored.execution_options(), first.execution_options())
        second.dsv4_chunk_tokens = "1"
        restored.dsv4_chunk_tokens = "0"
        self.assertEqual(first.dsv4_chunk_tokens, "1")
        args = ModelArgs()
        args.dsv4_ppu_config = first
        restored_args = pickle.loads(pickle.dumps(args))
        self.assertEqual(restored_args.dsv4_ppu_config, first)
        self.assertIsNot(restored_args.dsv4_ppu_config, first)

    def test_process_environment_cannot_override_frozen_config(self):
        config = self.parse({"DSV4_PPU_DECODE_ATTN_PROFILE": "auto"})
        with patch.dict(os.environ, {"DSV4_PPU_DECODE_ATTN_PROFILE": "large_ep_full"}):
            self.assertEqual(
                config.execution_options()["DSV4_PPU_DECODE_ATTN_PROFILE"], "auto"
            )


if __name__ == "__main__":
    unittest.main()

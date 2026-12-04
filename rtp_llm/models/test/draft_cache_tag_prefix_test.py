import unittest
from types import SimpleNamespace

from rtp_llm.models_py.utils.kvcache import (
    DRAFT_CACHE_TAG_PREFIX,
    declare_draft_cache_tags,
)


class _Desc:
    def __init__(self, tag):
        self.tag = tag


def _config(desc_tags):
    return SimpleNamespace(
        kv_cache_spec_descs=[[_Desc(tag) for tag in layer] for layer in desc_tags]
    )


class DeclareDraftCacheTagsTest(unittest.TestCase):
    def test_prefix_is_mtp(self):
        self.assertEqual(DRAFT_CACHE_TAG_PREFIX, "mtp_")

    def test_prefixes_every_desc(self):
        config = _config([["swa_kv", "csa_kv"], ["swa_kv"]])
        declare_draft_cache_tags(config)
        self.assertEqual(
            [desc.tag for layer in config.kv_cache_spec_descs for desc in layer],
            ["mtp_swa_kv", "mtp_csa_kv", "mtp_swa_kv"],
        )
        self.assertEqual(config.cache_tag_prefix, "mtp_")

    def test_is_idempotent(self):
        config = _config([["full"], ["mtp_full"]])
        declare_draft_cache_tags(config)
        declare_draft_cache_tags(config)
        self.assertEqual(
            [layer[0].tag for layer in config.kv_cache_spec_descs],
            ["mtp_full", "mtp_full"],
        )

    def test_invalid_tag_leaves_previous_layers_unchanged(self):
        for prefix, invalid in (
            ("mtp_", SimpleNamespace()),
            ("mtp_", _Desc(None)),
            ("mtp_", _Desc("")),
            ("mtp_", _Desc("mtp_")),
            ("draft_", _Desc("draft_")),
        ):
            original_fields = vars(invalid).copy()
            with self.subTest(prefix=prefix, descriptor=original_fields):
                config = _config([["full"]])
                config.kv_cache_spec_descs.append([invalid])
                with self.assertRaisesRegex(ValueError, r"layer 1\b"):
                    declare_draft_cache_tags(config, prefix)
                self.assertEqual(config.kv_cache_spec_descs[0][0].tag, "full")
                self.assertEqual(vars(invalid), original_fields)
                self.assertFalse(hasattr(config, "cache_tag_prefix"))

    def test_empty_descs_declares_nothing(self):
        config = _config([])
        declare_draft_cache_tags(config)
        self.assertFalse(hasattr(config, "cache_tag_prefix"))

    def test_main_style_canonical_tag_is_never_left_unprefixed(self):
        config = _config([["default"]])
        declare_draft_cache_tags(config)
        self.assertEqual(config.kv_cache_spec_descs[0][0].tag, "mtp_default")


if __name__ == "__main__":
    unittest.main()

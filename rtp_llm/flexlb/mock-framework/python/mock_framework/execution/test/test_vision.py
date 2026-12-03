import pytest


def test_vit_is_a_shared_engine_without_backend_configuration():
    from mock_framework.config import ConfigError
    from mock_framework.config.compiler import compile_environment

    vision = {"config": {"mock.compute.forward.expression": "1"}}
    assert "engine" not in compile_environment({"vit": vision})["vit"]
    with pytest.raises(ConfigError):
        compile_environment({"vit": dict(vision, engine="rtp")})

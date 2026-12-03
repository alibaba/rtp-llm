import pytest
from mock_framework.config import load_yaml
from mock_framework.execution.step.step_registry import StepRegistry
from mock_framework.execution.test.helpers import FRAMEWORK

ROOT = FRAMEWORK


@pytest.fixture
def registry():
    return StepRegistry.standard()


@pytest.fixture
def case_data():
    return load_yaml(
        ROOT / "python/mock_framework/config/test/fixtures/compile_case.yaml"
    )


@pytest.fixture
def compile_data(tmp_path, registry):
    import yaml
    from mock_framework.config import compile_case

    def compile_(data, *, interfaces=None):
        path = tmp_path / "case.yaml"
        path.write_text(
            yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )
        return compile_case(
            path, interfaces or registry, shared_root=tmp_path / "shared"
        )

    return compile_

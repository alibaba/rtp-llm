"""Check Mock Case conventions in the snapshot that Git will commit."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from yaml.nodes import MappingNode, ScalarNode, SequenceNode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from mock_framework.role_config_path import resolve_role_config_path

CASES = "rtp_llm/flexlb/mock-framework/cases"
STEP_FIELDS = (
    "id",
    "describe",
    "interface",
    "args",
    "expect",
    "timeout",
    "wait_after",
    "background",
)


def mapping_field(node, name):
    if isinstance(node, MappingNode):
        for key, value in node.value:
            if isinstance(key, ScalarNode) and key.value == name:
                return value
    return None


def check_step_order(document):
    phases = mapping_field(document, "phases")
    if not isinstance(phases, SequenceNode):
        return
    for phase in phases.value:
        steps = mapping_field(phase, "steps")
        if not isinstance(steps, SequenceNode):
            continue
        for step in steps.value:
            if not isinstance(step, MappingNode):
                continue
            fields = [key.value for key, _ in step.value if isinstance(key, ScalarNode)]
            expected = [key for key in STEP_FIELDS if key in fields]
            expected.extend(key for key in fields if key not in STEP_FIELDS)
            if fields != expected or not fields or fields[0] != "id":
                step_id = mapping_field(step, "id")
                name = (
                    step_id.value if isinstance(step_id, ScalarNode) else "<missing id>"
                )
                line = step.start_mark.line + 1
                yield f"line {line}, step {name!r}: order fields as {' → '.join(STEP_FIELDS)}"


def check_case(case_file, *, check_order):
    case_file = resolve_role_config_path(case_file.name, case_file.parent, "case.yaml")
    source = case_file.read_text(encoding="utf-8")
    document = yaml.safe_load(source)
    if not isinstance(document, dict):
        raise ValueError("Case YAML must be a mapping")
    environment = document.get("environment", {})
    if not isinstance(environment, dict):
        raise ValueError("environment: expected a mapping")
    for role, component in environment.items():
        if not isinstance(component, dict):
            raise ValueError(f"environment.{role}: expected a mapping")
        config = component.get("config")
        if isinstance(config, str):
            field = f"environment.{role}.config"
            config_file = resolve_role_config_path(config, case_file.parent, field)
            if not config_file.is_file():
                raise ValueError(f"{field}: {config!r} is not a staged file")
    if check_order:
        yield from check_step_order(yaml.compose(source, Loader=yaml.SafeLoader))


def check_master_config(path):
    source = path.read_text(encoding="utf-8")
    document = yaml.compose(source, Loader=yaml.SafeLoader)
    if not isinstance(document, MappingNode):
        yield "expected a YAML mapping"
        return

    fields = {
        key.value: (key, value)
        for key, value in document.value
        if isinstance(key, ScalarNode)
    }
    lines = source.splitlines()
    for field in ("FLEXLB_CONFIG", "MODEL_SERVICE_CONFIG"):
        key, node = fields.get(field, (None, None))
        if (
            key is None
            or not isinstance(node, ScalarNode)
            or node.style != "|"
            or key.start_mark.line != node.start_mark.line
        ):
            yield f"{field}: use a YAML literal block (|-)"
            continue
        header = lines[node.start_mark.line][node.start_mark.column :]
        if header.partition("#")[0].strip() != "|-":
            yield f"{field}: use a YAML literal block (|-)"
            continue

        try:
            value = json.loads(node.value)
            formatted = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
        except ValueError as error:
            yield f"{field}: invalid JSON: {error}"
            continue

        if not isinstance(value, dict):
            yield f"{field}: expected a JSON object"
            continue
        content = [line.rstrip() for line in node.value.splitlines() if line.strip()]
        if content != formatted.splitlines():
            yield f"{field}: expand JSON with two-space indentation"


def main():
    repo = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], text=True
    ).strip()
    staged_files = subprocess.check_output(
        ["git", "ls-files", "-z", "--", CASES, ":(glob)**/configs/master.yaml"],
        cwd=repo,
    )
    changed_cases = subprocess.check_output(
        [
            "git",
            "diff",
            "--cached",
            "--name-only",
            "--diff-filter=ACMRT",
            "-z",
            "--",
            CASES,
        ],
        cwd=repo,
    )
    changed_paths = {
        Path(path) for path in os.fsdecode(changed_cases).split("\0") if path
    }
    errors = []
    # The snapshot also excludes untracked files that could mask a staged deletion.
    with TemporaryDirectory(prefix="mock-cases-") as snapshot:
        root = Path(snapshot)
        subprocess.run(
            ["git", "checkout-index", "--stdin", "-z", f"--prefix={root}/"],
            input=staged_files,
            cwd=repo,
            check=True,
        )
        case_files = sorted((root / CASES).rglob("case.yaml"))
        master_files = sorted(root.glob("**/configs/master.yaml"))
        for path in case_files + master_files:
            relative = path.relative_to(root)
            try:
                if path.name == "case.yaml":
                    findings = check_case(path, check_order=relative in changed_paths)
                else:
                    findings = check_master_config(path)
                errors.extend(f"{relative}: {error}" for error in findings)
            except (ValueError, OSError, yaml.YAMLError) as error:
                errors.append(f"{relative}: {error}")
    if errors:
        print("\n".join(errors), file=sys.stderr)
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())

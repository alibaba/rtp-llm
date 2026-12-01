#!/usr/bin/env bash
set -euo pipefail
framework_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
"$framework_dir/scripts/build-mock-java-runtime.sh" -DskipTests
uv run --locked --group master-integration --directory "$framework_dir" pytest integration_tests "$@"

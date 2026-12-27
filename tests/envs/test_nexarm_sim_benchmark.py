# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.util
import json
import subprocess
import sys

import pytest

from lerobot_env_nexarm import sim_benchmark


def test_benchmark_registers_policy_types(tmp_path):
    """The CLI must resolve a checkpoint's policy type itself, so it runs in a process that imported no policy."""
    (tmp_path / "config.json").write_text(json.dumps({"type": "act"}))
    command = [sys.executable, "-m", "lerobot_env_nexarm.sim_benchmark", "--policy", f"act={tmp_path}"]
    subprocess.run([*command, "--device", "cpu", "--output-dir", str(tmp_path / "out")], check=False)
    (result,) = json.loads((tmp_path / "out" / "benchmark.json").read_text())["results"]
    # Loading went past the type to the feature checks, which this empty checkpoint fails.
    assert result["error"] == "ValueError: Policy checkpoint has no canonical 'action' feature"


@pytest.mark.skipif(
    importlib.util.find_spec("lerobot_policy_dem") is not None, reason="the dem extra is installed"
)
def test_benchmark_names_the_extra_of_a_missing_policy_type(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"type": "dem"}))
    args = sim_benchmark.parse_args(["--policy", f"dem={tmp_path}", "--device", "cpu"])
    with pytest.raises(ValueError, match="--extra dem"):
        sim_benchmark.benchmark_policy(args.policy[0], args)

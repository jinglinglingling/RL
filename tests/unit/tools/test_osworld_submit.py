# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("external_series", [False, True], ids=["default", "external"])
def test_osworld_submit_mount_covers_segment_logs(
    tmp_path: Path, external_series: bool
) -> None:
    checkout = tmp_path / "checkout"
    scripts_path = Path("examples/nemo_gym/osworld_v2")
    scripts = checkout / scripts_path
    scripts.mkdir(parents=True)
    for name in (
        "submit.sh",
        "runtime_env.sh",
        "node_setup.sh",
        "prepare_gym_agent.sh",
        "driver.sh",
    ):
        shutil.copyfile(REPO_ROOT / scripts_path / name, scripts / name)
    shutil.copyfile(REPO_ROOT / "ray.sub", checkout / "ray.sub")
    # The dry run checks submodule files exist but never imports either package.
    bridge = checkout / "3rdparty/Megatron-Bridge-workspace/Megatron-Bridge"
    for entry in (
        "src/megatron/bridge/__init__.py",
        "3rdparty/Megatron-LM/megatron/core/__init__.py",
    ):
        path = bridge / entry
        path.parent.mkdir(parents=True)
        path.touch()

    inputs = tmp_path / "inputs"
    model = inputs / "model"
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}\n")
    (inputs / "template.jinja").touch()
    (inputs / "train.jsonl").write_text("{}\n")
    (inputs / "container.sqsh").touch()
    results_root = tmp_path / "results"
    runtime_libs = results_root / ".cache" / "runtime-libs"
    runtime_libs.mkdir(parents=True)
    for lib in (
        "libopenblas.so.0",
        "libgfortran.so.5",
        "libquadmath.so.0",
        "libgcc_s.so.1",
    ):
        (runtime_libs / lib).touch()

    values = {
        "CONTAINER": str(inputs / "container.sqsh"),
        "NANO_OMNI_MODEL_NAME": str(model),
        "NANO_OMNI_CHAT_TEMPLATE": str(inputs / "template.jinja"),
        "OSWORLD_GRPO_TRAIN_DATA": str(inputs / "train.jsonl"),
        "OPENSANDBOX_BASE_URL": "https://unused.invalid",
        "SLURM_ACCOUNT": "test",
        "SLURM_PARTITION": "test",
        "OSWORLD_RESULTS_ROOT": str(results_root),
        "OSWORLD_RUN_NAME": "test-series",
        "OSWORLD_VERIFY_CONTAINER_SHA256": "0",
        "OSWORLD_SUBMIT_DRY_RUN": "1",
    }
    series_root = results_root / "test-series"
    if external_series:
        series_root = tmp_path / "external-series"
        values["OSWORLD_SERIES_ROOT"] = str(series_root)
    env_file = tmp_path / "osworld.env"
    env_file.write_text(
        "".join(f"{key}={shlex.quote(value)}\n" for key, value in values.items())
    )

    # Prevent accidental Slurm submission even if dry-run handling regresses.
    sbatch = tmp_path / "sbatch"
    sbatch.write_text("#!/bin/bash\nexit 99\n")
    sbatch.chmod(0o755)
    completed = subprocess.run(
        ["bash", str(scripts / "submit.sh"), str(env_file)],
        cwd=checkout,
        env={"PATH": f"{tmp_path}:{os.defpath}"},
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode == 0, completed.stderr
    output = dict(line.split("=", 1) for line in completed.stdout.splitlines())
    assert output["dry_run"] == "ok"
    assert Path(output["series_root"]) == series_root
    identity_mounts = {
        Path(source)
        for mount in output["mounts"].split(",")
        for source, target in [mount.split(":", 1)]
        if source == target
    }
    log_dir = series_root / "segments" / "segment-001"
    assert identity_mounts.intersection(log_dir.parents) == {
        series_root if external_series else results_root
    }
    assert Path(output["checkpoint_dir"]) not in identity_mounts


@pytest.mark.parametrize("failure", [None, "sync", "probe"])
def test_osworld_prepare_reconciles_cached_components_before_marking_ready(
    tmp_path: Path, failure: str | None
) -> None:
    gym = tmp_path / "Gym checkout"
    venv_root = tmp_path / "venv cache"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "events"
    gym_source = REPO_ROOT / "3rdparty/Gym-workspace/Gym"
    setup_helper = Path("nemo_gym/utils/venv_setup.py")
    (gym / setup_helper).parent.mkdir(parents=True)
    shutil.copyfile(gym_source / setup_helper, gym / setup_helper)

    def executable(path: Path, script: str) -> None:
        path.write_text("#!/bin/bash\nset -eu\n" + script)
        path.chmod(0o755)

    executable(bin_dir / "uv", 'test "$1" = --version\n')
    driver = bin_dir / "driver-python"
    executable(
        driver,
        f'if [[ "$1" == -c ]]; then echo 2.58.0; else exec {shlex.quote(sys.executable)} "$@"; fi\n',
    )

    locked_env = gym / "nemo_gym/server_runtime/supervisor/_locked_env.py"
    locked_env.parent.mkdir(parents=True)
    locked_env.write_text(
        """\
import os
import sys
from pathlib import Path

args = dict(zip(sys.argv[1::2], sys.argv[2::2], strict=True))
project = Path(args["--project"])
relative = project.relative_to(os.environ["OSWORLD_GYM_ROOT"])
assert Path(args["--venv"]) == Path(os.environ["NEMO_GYM_VENV_DIR"]) / relative / ".venv"
assert args["--python"] == os.environ["OSWORLD_COMPONENT_PYTHON"]
assert args["--constraint"] == "ray==2.58.0"
with open(os.environ["TEST_LOG"], "a") as log:
    print("sync", project.name, (project / "uv.lock").read_text().strip(), file=log)
if project.name == "vllm_model" and os.environ["TEST_FAILURE"] == "sync":
    sys.exit(7)
"""
    )

    markers = {}
    for relative in (
        Path("responses_api_agents/osworld_agent"),
        Path("responses_api_models/vllm_model"),
        Path("environment_servers/legacy_agent"),
    ):
        component = gym / relative
        component.mkdir(parents=True)
        (component / "pyproject.toml").touch()
        (component / "uv.lock").write_text("current-lock\n")
        venv = venv_root / relative / ".venv"
        (venv / "bin").mkdir(parents=True)
        (venv / "bin/activate").touch()
        marker = venv / ".nemo-gym-setup-complete"
        marker.touch()
        markers[relative.name] = marker
        executable(
            venv / "bin/python",
            f"""\
if [[ "$1" == -c && "$2" != *print* ]]; then
  echo "probe {relative.name}" >> "$TEST_LOG"
  if [[ {relative.name} == vllm_model && "$TEST_FAILURE" == probe ]]; then exit 8; fi
fi
""",
        )
    agent = gym / "responses_api_agents/osworld_agent"
    (agent / "runtime_dependencies.py").touch()
    executable(agent / "install_optional_runtime_deps.sh", "exit 0\n")

    def run_setup(fail: str | None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                "bash",
                str(REPO_ROOT / "examples/nemo_gym/osworld_v2/prepare_gym_agent.sh"),
            ],
            env={
                "PATH": f"{bin_dir}:{os.defpath}",
                "OSWORLD_DRIVER_PYTHON": str(driver),
                "OSWORLD_COMPONENT_PYTHON": sys.executable,
                "OSWORLD_GYM_ROOT": str(gym),
                "NEMO_GYM_VENV_DIR": str(venv_root),
                "TEST_LOG": str(log),
                "TEST_FAILURE": fail or "",
            },
            capture_output=True,
            text=True,
            timeout=30,
        )

    expected_events = [
        event
        for name in markers
        for event in (f"sync {name} current-lock", f"probe {name}")
    ]
    first = run_setup(failure)
    if failure:
        assert first.returncode == {"sync": 7, "probe": 8}[failure], first.stderr
        assert (
            log.read_text().splitlines()
            == expected_events[: 3 if failure == "sync" else 4]
        )
        assert not markers["vllm_model"].exists()
        assert markers["osworld_agent"].exists()
        log.unlink()
        first = run_setup(None)

    assert first.returncode == 0, first.stderr
    assert log.read_text().splitlines() == expected_events
    assert all(marker.is_file() for marker in markers.values())


def _extract_ray_sub_setup_and_start_block(role: str) -> str:
    """Extract the production setup-and-start snippet from ray.sub."""
    source = (REPO_ROOT / "ray.sub").read_text()
    section_marker = (
        "head_cmd=$(cat <<EOF" if role == "head" else "worker_cmd=$(cat <<EOF"
    )
    section_start = source.index(section_marker)
    setup_marker = (
        '  if [[ -n "$SETUP_COMMAND_FILE" ]] && [[ -f "$SETUP_COMMAND_FILE" ]]; then'
    )
    block_start = source.index(setup_marker, section_start)
    if role == "head":
        end_marker = "\n    break\n  fi"
    else:
        end_marker = "\nEOFINNER"
    block_end = source.index(end_marker, block_start) + len(end_marker)
    block = source[block_start:block_end]
    if role == "head":
        # Replace loop-only `break` with `exit 0` so the snippet runs outside the retry loop
        # while preserving `if cat <<EOFINNER | bash; then ... fi` and non-`set -e` semantics.
        block = block.replace("\n    break\n  fi", "\n    exit 0\n  fi")
    return block


@pytest.mark.parametrize("role", ["head", "worker"])
@pytest.mark.parametrize("setup_fails", [True, False], ids=["setup_fails", "setup_ok"])
def test_ray_sub_setup_command_failure_exits_before_ray_start(
    tmp_path: Path, role: str, setup_fails: bool
) -> None:
    events = tmp_path / "events.log"
    setup_script = tmp_path / "setup.sh"
    setup_script.write_text(
        f'#!/bin/bash\necho "setup" >> {shlex.quote(str(events))}\n'
        f"exit {7 if setup_fails else 0}\n"
    )
    setup_script.chmod(0o755)

    fake_ray = tmp_path / "fake-ray"
    fake_ray.write_text(
        f'#!/bin/bash\necho "ray $*" >> {shlex.quote(str(events))}\nexit 0\n'
    )
    fake_ray.chmod(0o755)

    snippet = _extract_ray_sub_setup_and_start_block(role)
    # Render the extracted snippet through bash's heredoc expansion just as ray.sub builds
    # head_cmd / worker_cmd, then execute the rendered script with ray.sub's error mode
    # (set -o pipefail on head, no set -e on either role).
    render_env = {
        "PATH": os.defpath,
        "SETUP_COMMAND_FILE": str(setup_script),
        "RAY_CLI": str(fake_ray),
        "head_node_ip": "127.0.0.1",
        "ip_head": "127.0.0.1:6379",
        "PORT": "6379",
        "RAY_CLIENT_SERVER_PORT": "10001",
        "DASHBOARD_PORT": "8265",
        "MIN_WORKER_PORT": "20000",
        "MAX_WORKER_PORT": "20100",
        "NODE_MANAGER_PORT": "1301",
        "OBJECT_MANAGER_PORT": "1401",
        "RUNTIME_ENV_AGENT_PORT": "1501",
        "DASHBOARD_AGENT_GRPC_PORT": "1601",
        "DASHBOARD_AGENT_LISTEN_PORT": "1701",
        "METRICS_EXPORT_PORT": "1801",
        "RAY_DEBUGGER_ARGS": "",
        "num_retries": "1",
        "WORKER_NUM_RETRIES": "1",
    }
    rendered = subprocess.run(
        ["bash", "-c", f"cat <<EOF\n{snippet}\nEOF"],
        env=render_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    ).stdout

    error_mode = "set -o pipefail\n" if role == "head" else ""
    runtime_script = f"{error_mode}count=0\nSLURM_PROCID=0\nRAY_RESOURCES='{{}}'\nHEAD_RAY_RESOURCE_ARGS=''\n{rendered}\n"
    completed = subprocess.run(
        ["bash", "-c", runtime_script],
        env={"PATH": os.defpath},
        capture_output=True,
        text=True,
        timeout=30,
    )

    recorded = events.read_text().splitlines()
    assert recorded[0] == "setup"
    if setup_fails:
        assert completed.returncode != 0
        assert not any(line.startswith("ray ") for line in recorded), recorded
    else:
        assert completed.returncode == 0, completed.stderr
        expected_flag = "--head" if role == "head" else "--address 127.0.0.1:6379"
        assert any(
            line.startswith("ray start ") and expected_flag in line for line in recorded
        ), recorded


def test_ray_sub_attach_helper_uses_container_workdir() -> None:
    source = (REPO_ROOT / "ray.sub").read_text()
    assert 'CONTAINER_CWD="$CONTAINER_WORKDIR"' in source
    assert "scontrol show job" not in source
    assert "--container-name=ray-head --container-workdir=$CONTAINER_CWD" in source
    assert "--container-name=ray-worker --container-workdir=$CONTAINER_CWD" in source


def _run_submit_preflight(
    tmp_path: Path, **settings: str
) -> subprocess.CompletedProcess[str]:
    submit_script = REPO_ROOT / "examples/nemo_gym/osworld_v2/submit.sh"
    env_file = tmp_path / "submit.env"
    env_file.write_text(
        "".join(f"{name}={shlex.quote(value)}\n" for name, value in settings.items())
    )
    return subprocess.run(
        ["bash", str(submit_script), str(env_file)],
        env={"PATH": os.environ["PATH"]},
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )


@pytest.mark.parametrize(
    "driver,expected",
    [
        ("driver.sh", "requires OSWORLD_SANDBOX_PROVIDER=opensandbox for training"),
        ("eval_driver.sh", "Required variable is unset: CONTAINER"),
    ],
)
def test_molt_provider_guard_only_applies_to_training(
    tmp_path: Path, driver: str, expected: str
) -> None:
    result = _run_submit_preflight(
        tmp_path,
        OSWORLD_DRIVER_SCRIPT=driver,
        OSWORLD_SANDBOX_PROVIDER="agentenv",
        OSWORLD_EVAL_MODE="sft",
    )
    assert result.returncode == 2
    assert expected in result.stderr


@pytest.mark.parametrize("mode", ["sft", "checkpoint"])
@pytest.mark.parametrize(
    "provider,config,requires_config",
    [
        pytest.param("agentenv", None, True, id="agentenv-unset"),
        pytest.param("agentenv", "", True, id="agentenv-empty"),
        pytest.param("agentenv", "agentenv.yaml", False, id="agentenv-explicit"),
        pytest.param("opensandbox", None, False, id="opensandbox-default"),
    ],
)
def test_submit_eval_config_preflight(
    tmp_path: Path,
    mode: str,
    provider: str,
    config: str | None,
    requires_config: bool,
) -> None:
    container = str(tmp_path / "missing.sqsh")
    settings = {
        "OSWORLD_DRIVER_SCRIPT": "eval_driver.sh",
        "OSWORLD_EVAL_MODE": mode,
        "OSWORLD_SANDBOX_PROVIDER": provider,
        "CONTAINER": container,
        "NANO_OMNI_MODEL_NAME": str(tmp_path),
        "NANO_OMNI_CHAT_TEMPLATE": str(tmp_path),
        "SLURM_ACCOUNT": "test",
        "SLURM_PARTITION": "test",
        "OSWORLD_RESULTS_ROOT": str(tmp_path),
        "OSWORLD_GRPO_VAL_DATA": str(tmp_path),
        "OSWORLD_EVAL_CHECKPOINT_DIR": str(tmp_path),
    }
    if provider == "agentenv":
        settings.update(
            AGENTENV_URL="https://example.invalid",
            AGENTENV_API_KEY="placeholder",
            AGENTENV_TEMPLATE="placeholder",
        )
    else:
        settings["OPENSANDBOX_BASE_URL"] = "https://example.invalid"
    if config is not None:
        settings["OSWORLD_EVAL_CONFIG"] = config

    result = _run_submit_preflight(tmp_path, **settings)

    assert result.returncode == 2
    expected = (
        "Required variable is unset: OSWORLD_EVAL_CONFIG"
        if requires_config
        else f"Required file does not exist: {container}"
    )
    assert expected in result.stderr


@pytest.mark.parametrize(
    "extra_settings",
    [
        pytest.param({}, id="standard-evaluators-default"),
        pytest.param(
            {"OSWORLD_RLVR_FUNCTIONS_ROOT": "EXISTING_DIR"},
            id="frozen-evaluators-only",
        ),
        pytest.param(
            {
                "OSWORLD_RLVR_FUNCTIONS_ROOT": "EXISTING_DIR",
                "OSWORLD_EVALUATOR_TOOLS_ROOT": "EXISTING_DIR",
            },
            id="frozen-and-tools",
        ),
    ],
)
def test_fr_submit_uses_bundled_harness_without_external_inputs(
    tmp_path: Path, extra_settings: dict[str, str]
) -> None:
    container = str(tmp_path / "missing.sqsh")
    settings = {
        "OSWORLD_RECIPE": "flashreinforce-b32n4",
        "OSWORLD_SANDBOX_PROVIDER": "agentenv",
        "CONTAINER": container,
        "NANO_OMNI_MODEL_NAME": str(tmp_path),
        "NANO_OMNI_CHAT_TEMPLATE": str(tmp_path),
        "SLURM_ACCOUNT": "test",
        "SLURM_PARTITION": "test",
        "OSWORLD_RESULTS_ROOT": str(tmp_path),
        "AGENTENV_URL": "https://example.invalid",
        "AGENTENV_API_KEY": "placeholder",
        "AGENTENV_TEMPLATE": "placeholder",
        "OSWORLD_GRPO_TRAIN_DATA": str(tmp_path),
    }
    for key, value in extra_settings.items():
        settings[key] = str(tmp_path) if value == "EXISTING_DIR" else value
    result = _run_submit_preflight(tmp_path, **settings)
    assert result.returncode == 2
    assert f"Required file does not exist: {container}" in result.stderr


def test_fr_submit_validates_optional_evaluator_paths_when_set(tmp_path: Path) -> None:
    container = tmp_path / "container.sqsh"
    container.write_bytes(b"placeholder")
    chat_template = tmp_path / "chat_template.jinja"
    chat_template.write_text("")
    train_data = tmp_path / "train.jsonl"
    train_data.write_text("{}\n")
    missing_funcs = tmp_path / "missing_funcs"
    result = _run_submit_preflight(
        tmp_path,
        OSWORLD_RECIPE="flashreinforce-b32n4",
        OSWORLD_SANDBOX_PROVIDER="agentenv",
        CONTAINER=str(container),
        NANO_OMNI_MODEL_NAME=str(tmp_path),
        NANO_OMNI_CHAT_TEMPLATE=str(chat_template),
        SLURM_ACCOUNT="test",
        SLURM_PARTITION="test",
        OSWORLD_RESULTS_ROOT=str(tmp_path),
        AGENTENV_URL="https://example.invalid",
        AGENTENV_API_KEY="placeholder",
        AGENTENV_TEMPLATE="placeholder",
        OSWORLD_GRPO_TRAIN_DATA=str(train_data),
        OSWORLD_RLVR_FUNCTIONS_ROOT=str(missing_funcs),
    )
    assert result.returncode == 2
    assert f"Required directory does not exist: {missing_funcs}" in result.stderr

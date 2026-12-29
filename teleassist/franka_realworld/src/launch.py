#!/usr/bin/env python3
"""Starts teleop through the existing GELLO workflow, with the assist node in between."""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys

import yaml

from delay import PUSH_STEP_MM
from paths import ROOT, WORKSPACE
from observation import model_tag
from probe import STEP_SIZES_MM
from report import save_report

GPU_PYTHON = WORKSPACE / "envs/teleassist/bin/python"


def load_config(path, space=None):
    config = yaml.safe_load(path.read_text())
    residual, steering, learning = config["residual"], config["steering"], config["learning"]
    space = space or config.get("action_space", "eef")
    if space == "joint":
        # Session configs and reports show only the limits this controller uses.
        residual.pop("max_step_mm", None)
        residual.pop("max_step_deg", None)
    else:
        for key in ("max_step_mm", "max_step_deg"):
            if not math.isfinite(residual[key]) or residual[key] <= 0:
                raise ValueError(f"residual.{key} must be positive")
    for name, value in [("control_hz", config["control_hz"]),
                        ("steering.moving_mm", steering["moving_mm"]),
                        ("steering.moving_deg", steering["moving_deg"])]:
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name}은 0보다 커야 합니다: {value}")
    if "workspace_m" in residual:
        for axis in "xyz":
            low, high = residual["workspace_m"][axis]
            if not (math.isfinite(low) and math.isfinite(high) and low < high):
                raise ValueError(f"Invalid residual.workspace_m.{axis} range")
    if config["policy"]["noise_mm"] < 0:
        raise ValueError("policy.noise_mm은 0 이상이어야 합니다.")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", str(learning["name"])):
        raise ValueError("learning.name에는 영문, 숫자, _, -만 쓸 수 있습니다.")
    first, last = learning["correction_steps"]
    if not (isinstance(first, int) and isinstance(last, int) and 0 <= first <= last <= 30):
        raise ValueError("learning.correction_steps는 [작은 step, 큰 step]이어야 합니다 (0~30의 정수).")
    pause_at = learning.get("pause_at_updates", 0)
    if type(pause_at) is not int or pause_at < 0:
        raise ValueError("learning.pause_at_updates must be a nonnegative integer")
    if not isinstance(learning.get("human_only", False), bool):
        raise ValueError("learning.human_only must be true or false")
    if learning.get("human_only"):
        learning["name"] += "_correction_mask"
    if not isinstance(learning["present_first"], bool):
        raise ValueError("learning.present_first는 true 또는 false여야 합니다.")
    if space not in ("eef", "joint", "xyz"):
        raise ValueError("action_space must be eef, joint or xyz")
    config["action_space"] = space
    if space == "joint":
        learning["correction_steps"] = [0, 0]  # Joint targets use the action itself.
        bound = residual["max_joint_step_deg"]
        if not math.isfinite(bound) or bound <= 0:
            raise ValueError("max_joint_step_deg must be positive")
        if config["policy"]["noise_mm"] != 0:
            raise ValueError("Joint mode requires noise_mm: 0")
        sigma = config["policy"].get("joint_noise_deg", 0)
        hold = config["policy"].get("noise_hold_steps", [3, 8])
        if type(sigma) not in (float, int) or not math.isfinite(sigma) or sigma < 0:
            raise ValueError("joint_noise_deg must be finite and nonnegative")
        if (not isinstance(hold, list) or len(hold) != 2 or any(type(i) is not int for i in hold)
                or not 1 <= hold[0] <= hold[1] < 2**63 - 1):
            raise ValueError("noise_hold_steps must be two ordered positive integers")
        if not sigma:
            learning["name"] += "_no_exploration"
    if space != "eef":
        learning["name"] += "_" + model_tag(config)
    learning["folder"] = str((path.parent / learning["folder"] / str(learning["name"])).resolve())
    config["session_root"] = str((path.parent / config["session_root"]).resolve())
    return config


def load_teleop_settings(session):
    """GELLO settings, with the gripper and arm-hold behaviour used for data collection."""
    import main as gello_workflow

    settings = gello_workflow.load_settings(WORKSPACE / "gello_cali/config.yaml")
    collection = yaml.safe_load((WORKSPACE / "collect_data/config.yaml").read_text())
    settings["gripper_signal"] = collection["gripper_signal"]
    settings["gello_arm_hold"] = collection["gello_arm_hold"]
    settings["output_root"] = str(session / "teleop")
    settings["verification"]["collection_managed"] = True    # teleop_flow handles the record button
    return settings


def route_robot_through_assist(verification):
    """Make the robot node listen to the assist node instead of GELLO.

    A ROS remap (rather than a new action_topic) keeps the existing latest-only QoS,
    which is selected by the original topic name.
    """
    original_arguments = verification.robot_arguments
    remap = "/gello/joint_command:=/teleassist/joint_command"
    verification.robot_arguments = lambda: original_arguments() + ["-r", remap]


class Session:
    """One run: its folder, its helper processes and the state shown in the UI."""

    def __init__(self, config):
        self.folder = Path(config["session_root"]) / datetime.now().strftime("%Y%m%d_%H%M%S")
        self.folder.mkdir(parents=True)
        self.config = config
        self.config_path = self.write_yaml("config.yaml", config)
        self.stop_requested = False

    def write_yaml(self, name, value):
        path = self.folder / name
        path.write_text(yaml.safe_dump(value, allow_unicode=True, sort_keys=False))
        return path

    def show(self, phase, error=""):
        path = self.folder / "ui_state.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"phase": phase, "error": error}, ensure_ascii=False))
        temporary.replace(path)

    def start(self, script, *arguments, python=sys.executable):
        import verification
        command = [python, "-B", "-u", str(ROOT / "src" / script), *map(str, arguments)]
        return verification.Child(command, self.folder / f"{Path(script).stem}.log", env=dict(os.environ))

    def flow_error(self):
        path = self.folder / "episode_flow.json"
        return json.loads(path.read_text())["error"] if path.is_file() else ""

    def teleop(self, settings, result):
        """Runs after HOME: GELLO + robot node (existing) with our own processes beside them."""
        import verification
        from joint_transport import joint_profile

        children = [self.start("assist_node.py", "--config", self.config_path,
                               "--joint-profile", joint_profile(settings),
                               "--log", self.folder / "signals.jsonl")]
        if self.config["mode"] in ("policy", "learn"):
            children.append(self.start("policy_node.py", "--config", self.config_path, "--session", self.folder,
                                       python=str(GPU_PYTHON)))
        if self.config["mode"] == "learn":
            Path(self.config["learning"]["folder"]).mkdir(parents=True, exist_ok=True)
            children.append(self.start("learner.py", "--config", self.config_path, "--session", self.folder,
                                       python=str(GPU_PYTHON)))
        previous_handler = signal.getsignal(signal.SIGINT)

        def stop_children():
            while children:
                children.pop().stop()    # assist_node last: following must be off before it stops

        def on_ready(result, state):
            settings_path = self.write_yaml("teleop_settings.yaml", settings)
            children.append(self.start("teleop_flow.py", "--settings", settings_path,
                                       "--session", self.folder))
            if self.config["mode"] in ("probe", "delay"):
                children.append(self.start(f"{self.config['mode']}.py", "--session", self.folder))
            signal.signal(signal.SIGINT, lambda *_: setattr(self, "stop_requested", True))
            self.show("running")
            print("준비 완료. GELLO 자세를 맞추고 record 버튼으로 시작하세요. 종료: UI 버튼 또는 Ctrl+C", flush=True)

        def on_status(state):
            if self.stop_requested or (self.folder / "ui_exit.request").exists():
                self.show("finalizing")
                stop_children()
                raise KeyboardInterrupt    # The normal way to end run_verification
            for child in children:
                child.check()

        try:
            return verification.run_verification(settings, result, on_ready, on_status)
        finally:
            signal.signal(signal.SIGINT, previous_handler)
            stop_children()


def run(config):
    import main as gello_workflow
    import verification
    from episode_flow import require_backend

    gello_workflow.ensure_motion_allowed()
    session = Session(config)
    print(f"세션: {session.folder}", flush=True)
    session.show("preparing")
    session.start("ui.py", "--session", session.folder)
    try:
        settings = load_teleop_settings(session.folder)
        require_backend(settings)
        route_robot_through_assist(verification)
        gello_workflow.run_workflow(settings, "verify", verifier=session.teleop)
    except KeyboardInterrupt:
        session.show("closed")
        raise
    except Exception as exc:
        session.show("error", session.flow_error() or str(exc))    # The window stays open
        raise
    session.show("closed")
    save_report(session.folder)


def choose_learning(config):
    """Pick a run before creating the session or starting any robot processes."""
    from experience import filenames
    data_file, actor_file, checkpoint_file = filenames(config)
    from ui import learning_dialog

    learning = config["learning"]
    base = Path(learning["folder"]).parent
    runs = {}
    # Short sessions can have recorded data before the first optimizer update.
    for file in Path(config["session_root"]).glob(f"*/{data_file}"):
        if file.stat().st_size:
            name = yaml.safe_load((file.parent / "config.yaml").read_text())["learning"]["name"]
            if re.fullmatch(r"[A-Za-z0-9_-]+", name):
                runs[name] = "Data only"
    for folder in base.glob("*"):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", folder.name) or folder.is_symlink():
            continue
        actor = (folder / actor_file).is_file()
        trainer = (folder / checkpoint_file).is_file()
        if actor and trainer:
            runs[folder.name] = "Checkpoint"
        elif actor or trainer:
            runs.pop(folder.name, None)  # Never resume a partial checkpoint pair.

    prefix = learning["name"]
    fresh = prefix
    if fresh in runs or (base / fresh).exists():
        fresh += datetime.now().strftime("_%Y%m%d_%H%M%S")
    while fresh in runs or (base / fresh).exists():
        fresh += "_new"
    names = sorted(runs, reverse=True)
    if prefix in names:
        names.insert(0, names.pop(names.index(prefix)))
    selected = learning_dialog({name: runs[name] for name in names}, fresh)
    if selected is None:
        return False
    if selected != fresh and selected not in runs:
        raise ValueError("Unknown training run")
    learning.update(name=selected, folder=str(base / selected))
    print(f"Learning run: {selected}")
    return True


def run_tests():
    import unittest
    suite = unittest.defaultTestLoader.discover(str(ROOT / "src/tests"))
    return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1


def main():
    parser = argparse.ArgumentParser(description="GELLO teleop + residual policy")
    parser.add_argument("command", nargs="?", default="run", choices=["run", "probe", "delay", "policy", "learn", "report", "test"],
                        help="run: teleop, probe: residual 반응 측정, delay: 로봇 지연과 사람 반응 시간의 합 측정, policy: 학습된 policy만 실행, learn: 조종하면서 학습, report: 결과 다시 계산, test: 로봇 없이 검사")
    parser.add_argument("session", nargs="?", type=Path, help="report할 세션 폴더 (기본: 최근 세션)")
    parser.add_argument("--action-space", choices=["eef", "joint", "xyz"])
    args = parser.parse_args()
    if args.action_space and args.command not in ("learn", "policy"):
        parser.error("--action-space applies to learn and policy")
    if args.command == "test":
        return run_tests()
    config = load_config(ROOT / "config.yaml", args.action_space if args.command in ("learn", "policy") else "eef")
    if args.command == "report":
        save_report(args.session or max(Path(config["session_root"]).iterdir()))
        return 0
    if args.command == "learn" and not choose_learning(config):
        return 0
    if args.command in ("policy", "learn"):
        if not GPU_PYTHON.is_file():
            raise RuntimeError("먼저 ./run.sh setup-cuda를 실행하세요.")
        # Fail before HOME if the policy environment cannot use CUDA.
        subprocess.run([str(GPU_PYTHON), "-B", str(ROOT / "src/check_cuda.py"),
                        args.command, config["learning"]["folder"], "--action-space", config["action_space"]], check=True)
    config["mode"] = args.command
    if config["mode"] == "probe":
        config["residual"]["max_step_mm"] = max(STEP_SIZES_MM)
    if config["mode"] == "delay":
        config["residual"]["max_step_mm"] = PUSH_STEP_MM
    if args.command in ("learn", "policy", "probe", "delay") and "workspace_m" not in config["residual"]:
        print("No TeleAssist XYZ bounds. Residuals can move below the former Z limit. Check clearance.", flush=True)
    if args.command in ("learn", "policy") and config["action_space"] == "joint":
        print("Joint mode has no Cartesian step or cumulative offset cap. The arm can keep moving with GELLO still.", flush=True)
    if args.command == "learn" and config["action_space"] == "joint" and config["policy"].get("joint_noise_deg"):
        print("Joint exploration enabled. The robot can move automatically as soon as following starts, "
              "even before policy activation.", flush=True)
    run(config)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as exc:
        print("ERROR:", exc, file=sys.stderr)
        sys.exit(2)

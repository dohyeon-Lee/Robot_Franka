"""Summarises one session: GELLO rate, hand tremor, robot delay and tracking error."""
from collections import defaultdict
import json

import numpy as np
import yaml

from kinematics import FrankaArm
from paths import ROOT

REPORTS = ROOT / "reports"
STILL_WINDOW_S = 5.0
MAX_COMMAND_GAP_S = 0.3    # A longer gap means following was turned off


def load_signals(session):
    """{kind: {name: array over time}}"""
    records = defaultdict(lambda: defaultdict(list))
    for line in (session / "signals.jsonl").read_text().splitlines():
        record = json.loads(line)
        kind = record.pop("kind")
        for name, value in record.items():
            records[kind][name].append(value)
    return {kind: {name: np.array(values) for name, values in fields.items()}
            for kind, fields in records.items()}


def message_rate(times):
    gaps = np.diff(times)
    return {"hz": 1 / np.median(gaps), "max_gap_ms": gaps.max() * 1000}


def stillest_window(times, motion_mm, seconds=STILL_WINDOW_S):
    """Human motion per step in the quietest window, or None if the log is too short."""
    expected = seconds / np.median(np.diff(times))
    windows = [motion_mm[(times >= start) & (times < start + seconds)] for start in times]
    complete = [window for window in windows if len(window) >= 0.9 * expected]
    return min(complete, key=np.mean) if complete else None


def tracking(applied, state):
    """Delay that best explains the measured joints, and the error left after it."""
    command_times, commands = applied["t"], applied["action"][:, :7]
    delays = np.arange(0.0, 0.5, 0.01)
    inside = (state["t"] >= command_times[0] + delays[-1]) & (state["t"] <= command_times[-1])
    for i in np.flatnonzero(np.diff(command_times) > MAX_COMMAND_GAP_S):
        off_start, off_end = command_times[i], command_times[i + 1] + delays[-1]
        inside &= (state["t"] <= off_start) | (state["t"] >= off_end)
    if not inside.any():
        return None
    times, measured = state["t"][inside], state["joints"][inside, :7]

    def error(delay):
        delayed = [np.interp(times - delay, command_times, joint) for joint in commands.T]
        return np.abs(np.array(delayed).T - measured)

    errors = [error(delay) for delay in delays]
    best = int(np.argmin([e.mean() for e in errors]))
    return {"delay_ms": delays[best] * 1000, "error_rad": errors[best].mean(axis=0)}


def ee_model_mismatch_mm(state):
    """The NUC end effector must stay fixed relative to our flange; returns its spread."""
    arm = FrankaArm()
    offsets = []
    for joints, pose in zip(state["joints"], state["ee_pose"]):
        _, flange = arm.joint_frames(joints[:7])
        offsets.append(flange[:3, :3].T @ (pose[:3] - flange[:3, 3]))
    offsets = np.array(offsets)
    return np.linalg.norm(offsets - np.median(offsets, axis=0), axis=1).max() * 1000


def summary(session):
    signals = load_signals(session)
    config = yaml.safe_load((session / "config.yaml").read_text())
    lines = [f"세션              {session.name}",
             f"설정              {config['control_hz']:g} Hz, residual {config['residual']}"]

    if len(signals.get("command", {}).get("t", [])) > 1:
        rate = message_rate(signals["command"]["t"])
        lines.append(f"GELLO 수신 주기   {rate['hz']:.1f} Hz, 최대 공백 {rate['max_gap_ms']:.0f} ms")
    if "state" in signals:
        mismatch = ee_model_mismatch_mm(signals["state"])
        lines.append(f"EE 모델 차이      최대 {mismatch:.2f} mm (1 mm를 크게 넘으면 Jacobian 기준점 확인)")
    if "step" not in signals or "applied" not in signals:
        return lines + ["추종 구간이 없어 손떨림과 추종 오차는 계산하지 않았습니다."]

    step = signals["step"]
    lines.append(f"추종 시간         {len(step['t']) / config['control_hz']:.0f}초")
    still = stillest_window(step["t"], np.linalg.norm(step["human_motion"], axis=1) * 1000)
    if still is None:
        lines.append(f"손떨림            추종 시간이 {STILL_WINDOW_S:.0f}초보다 짧아 계산하지 않음")
    else:
        lines.append(f"손떨림            중앙값 {np.median(still):.2f}, 99% {np.percentile(still, 99):.2f} mm/step"
                     f" (가장 조용한 {STILL_WINDOW_S:.0f}초)")
    result = tracking(signals["applied"], signals["state"])
    if result is not None:
        errors = " ".join(f"{value:.4f}" for value in result["error_rad"])
        lines.append(f"로봇 지연         {result['delay_ms']:.0f} ms")
        lines.append(f"지연 보정 후 오차 J1..J7 {errors} rad")
    lines.append(f"residual 누적     최대 {np.abs(step['b']).max():.4f} rad")
    return lines


def save_report(session, folder=REPORTS):
    """Print the summary and keep it in a folder that is tracked by git."""
    text = "\n".join(summary(session))
    folder.mkdir(exist_ok=True)
    path = folder / f"{session.name}.txt"
    path.write_text(text + "\n")
    print(f"{text}\n저장: {path}", flush=True)

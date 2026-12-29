"""Summarises one session: GELLO rate, hand tremor, robot delay and tracking error."""
from collections import defaultdict
import gzip
import json

import numpy as np
import yaml

from kinematics import FrankaArm
from observation import HUMAN, POLICY
from paths import ROOT
from replay import UNDO_STEPS
from steering import human_moved, steering_limits

REPORTS = ROOT / "reports"
STILL_WINDOW_S = 5.0
MOVE_GAP_S = 0.5           # Probe steps further apart than this are separate moves
MAX_HAND_MOTION_MM = 2.0
REACT_MM = 1.0             # GELLO motion per step against a push that counts as the human reacting
EARLIEST_REACTION = 3      # Steps; anything sooner after a push is a coincidence
REACTION_WINDOW = 22       # Steps after a push in which the reaction is searched
MIN_REACTIONS = 10
PUSH_GAP_STEPS = 7         # Pushed steps further apart than this are separate pushes
LONG_GAP_MS = 150
RECORDS_PER_MINUTE = 30     # learner.jsonl has one record every 2 s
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
    return {"hz": 1 / np.median(gaps), "max_gap_ms": gaps.max() * 1000,
            "long_gaps": int((gaps * 1000 > LONG_GAP_MS).sum())}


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


def flange_poses(joints):
    arm = FrankaArm()
    return np.array([arm.joint_frames(q[:7])[1] for q in joints])


def ee_offsets(state):
    """End effector position in the flange frame; constant when our model matches the NUC."""
    flanges = flange_poses(state["joints"])
    return np.einsum("nji,nj->ni", flanges[:, :3, :3], state["ee_pose"][:, :3] - flanges[:, :3, 3])


def ee_model_mismatch_mm(state):
    offsets = ee_offsets(state)
    return np.linalg.norm(offsets - np.median(offsets, axis=0), axis=1).max() * 1000


def probe_moves(signals):
    """One row per probe move: requested size, step count, applied, measured and human motion (mm)."""
    step, state, command = signals["step"], signals["state"], signals["command"]
    ee_offset = np.median(ee_offsets(state), axis=0)
    human = flange_poses(command["human"])
    human_position = human[:, :3, :3] @ ee_offset + human[:, :3, 3]

    sent = np.flatnonzero(np.any(step["residual_requested"][:, :3] != 0, axis=1))
    groups = np.split(sent, np.flatnonzero(np.diff(step["t"][sent]) > MOVE_GAP_S) + 1)
    moves = []
    for group in groups:
        start, end = step["t"][group[0]], step["t"][group[-1]]
        before, after = (start - 0.5, start - 0.1), (end + 0.9, end + 1.4)

        def displacement(times, positions):
            return mean_between(times, positions, *after) - mean_between(times, positions, *before)

        applied = step["offset"][group[-1]] - (step["offset"][group[0] - 1] if group[0] else 0)    # Base frame
        robot = displacement(state["t"], state["ee_pose"][:, :3])
        hand = displacement(command["t"], human_position)
        direction = applied / np.linalg.norm(applied)
        moves.append({"size": np.linalg.norm(step["residual_requested"][group[0], :3]) * 1000,
                      "count": len(group),
                      "applied": np.linalg.norm(applied) * 1000,
                      "measured": (robot - hand) @ direction * 1000,
                      "hand": np.linalg.norm(hand) * 1000})
    return [move for move in moves if np.isfinite(move["measured"])]


def steering(step, config):
    """Per step: did the human move the arm (translation or rotation) or pull the trigger?"""
    return human_moved(step["human"], step["pull"], steering_limits(config))


def steering_per_grasp(step, config):
    """Seconds of steering for each gripper closing, for the first and the last third of them.

    The share of time spent steering hides progress: a faster human just starts the next object.
    """
    closed = step["closed"].ravel() > 0.5
    grasps = np.flatnonzero(closed[1:] & ~closed[:-1]) + 1
    if len(grasps) < 4:
        return f"물체당 조종 시간  잡기 {len(grasps)}번이라 계산하지 않음 (4번 이상 필요)"
    moving = steering(step, config)
    seconds = [part.sum() / config["control_hz"] for part in np.split(moving, grasps)[1:-1]]
    third = max(1, len(seconds) // 3)
    return (f"물체당 조종 시간  처음 {np.mean(seconds[:third]):.1f}초 → 마지막 {np.mean(seconds[-third:]):.1f}초"
            f" (잡기 {len(grasps)}번, 앞뒤 {third}번씩 평균)")


def gripper_changes(step):
    """Gripper changes by the policy and by the human, and how many of the policy's the human reverted."""
    changed_by = step["changed_by"].ravel()
    reverted, last_policy = 0, None
    for index, who in enumerate(changed_by):
        if step["step"][index] == 0:
            last_policy = None
        if who == POLICY:
            last_policy = index
        elif who == HUMAN:
            reverted += last_policy is not None and index - last_policy <= UNDO_STEPS
            last_policy = None
    return int((changed_by == POLICY).sum()), int((changed_by == HUMAN).sum()), reverted


def blocked_ratio(step):
    """Steps in which the residual asked to move but was (mostly) not applied: workspace or reach."""
    if "joint_requested" in step:
        request, actual = step["joint_requested"], step["joint_residual"]
    else:
        request, actual = step["residual_requested"][:, :3], step["residual"][:, :3]
    size = np.linalg.norm(request, axis=1)
    asked = size > 1e-6
    blocked = asked & (np.linalg.norm(actual, axis=1) < 0.5 * size)
    return blocked.sum() / max(asked.sum(), 1)


def policy_summary(session, step):
    records = [json.loads(line) for line in (session / "policy.jsonl").read_text().splitlines()]
    used = [record for record in records if "compute_ms" in record]
    if not used:
        return ["policy            실행된 step이 없음"]
    predictions = [record for record in used if not record.get("joint_exploration")]
    compute = np.array([record["compute_ms"] for record in predictions or used])
    timing_label = "policy 계산" if predictions else "탐색 계산"
    stale = sum(record.get("image_age_ms") is None for record in records)
    late = sum(record.get("late", False) for record in records)
    image_age = np.array([record["image_age_ms"] for record in used])
    weights_age = [record["weights_age_ms"] for record in used if record.get("weights_age_ms") is not None]
    by_policy, by_human, reverted = gripper_changes(step)
    return [
        f"{timing_label}       중앙값 {np.median(compute):.0f}, 99% {np.percentile(compute, 99):.0f} ms",
        f"policy 영상 지연  중앙값 {np.median(image_age):.0f}, 99% {np.percentile(image_age, 99):.0f} ms",
        f"policy 누락       step의 {np.mean(~step['residual_received']):.1%}, 영상 끊김 {stale} step, 지연 폐기 {late} step",
        *([f"가중치 나이       중앙값 {np.median(weights_age):.0f}, 99% {np.percentile(weights_age, 99):.0f} ms"]
          if weights_age else []),
        f"residual 막힘     움직이려 한 step의 {blocked_ratio(step):.1%} (요청의 절반 미만 적용)",
        f"그리퍼 변경       policy {by_policy}번 (사람이 {UNDO_STEPS} step 안에 되돌림 {reverted}번), 사람 {by_human}번",
    ]


def learning_summary(session):
    """Per minute of following: does the human steer less?"""
    records = [json.loads(line) for line in (session / "learner.jsonl").read_text().splitlines()]
    used = [record for record in records if record["moved"] is not None]
    if not used:
        return ["학습              쓸 수 있는 step이 없음"]
    zscore = "normalization_steps" in used[-1]
    lines = [f"학습              데이터 {used[-1]['steps']} step, 업데이트 {records[-1]['updates']}회",
             "  분   조종 시간   모방 오차   " + ("예측 z 벡터 길이" if zscore else "residual 크기")]
    if "eligible_chunks" in used[-1]:
        lines.insert(1, f"사람 개입 청크    누적 {used[-1]['eligible_chunks']}개")
    for start in range(0, len(used), RECORDS_PER_MINUTE):
        part = used[start:start + RECORDS_PER_MINUTE]

        def mean(name):
            values = [record[name] for record in part if name in record]
            return np.mean(values) if values else np.nan

        size = format(mean("action_size"), "10.2f" if zscore else "10.0%")
        lines.append(f"  {start // RECORDS_PER_MINUTE + 1:2d}   {mean('moved'):8.0%}   {mean('imitation_loss'):8.3f}"
                     f"   {size}")
    return lines


def mean_between(times, values, start, end):
    inside = (times >= start) & (times <= end)
    return values[inside].mean(axis=0) if inside.any() else np.full(values.shape[1], np.nan)


def probe_summary(signals):
    if not np.any(signals["step"]["residual_requested"][:, :3]):
        return ["residual 반응      보낸 residual이 없어 계산하지 않음"]
    groups = defaultdict(list)
    for move in probe_moves(signals):
        groups[round(move["size"]), move["count"]].append(move)
    lines = [f"residual 반응      (손이 {MAX_HAND_MOTION_MM:g} mm 넘게 움직인 동작은 제외)"]
    for (size, count), moves in sorted(groups.items()):
        still = [move for move in moves if move["hand"] <= MAX_HAND_MOTION_MM]
        text = f"  {size} mm x {count}회"
        if still:
            applied = np.mean([move["applied"] for move in still])
            measured = np.array([move["measured"] for move in still])
            text += (f"  보냄 {applied:5.1f} mm → 실제 {measured.mean():5.1f} mm"
                     f" ({measured.mean() / applied:4.0%}, 범위 {measured.min():.1f}~{measured.max():.1f})")
        lines.append(text + f"  유효 {len(still)}/{len(moves)}")
    return lines


def reactions(step):
    """For each push (delay.py): steps until the human starts to move back, and until half of that motion
    after the middle of the push. None when the human was moving already or did not react."""
    sent = np.flatnonzero(np.any(step["residual_requested"][:, :3] != 0, axis=1))
    number = step["step"].ravel()
    results = []
    if not len(sent):
        return results
    for push in np.split(sent, np.flatnonzero(np.diff(sent) > PUSH_GAP_STEPS) + 1):
        start, end = push[0], push[0] + REACTION_WINDOW
        if start < 5 or end >= len(number) or number[end] - number[start - 5] != REACTION_WINDOW + 5:
            continue                                     # Following was stopped meanwhile
        moved = step["residual"][push, :3].sum(axis=0)
        size = np.linalg.norm(moved)
        if size < 0.5 * np.linalg.norm(step["residual_requested"][push, :3].sum(axis=0)):
            continue                                     # Refused at the edge of the workspace
        back = -step["human"][start - 5:end + 1, :3] @ moved / size * 1000
        before, back = back[:5], back[5:]
        moving = back > REACT_MM
        onsets = np.flatnonzero(moving[:-1] & moving[1:])
        if np.abs(before).max() > REACT_MM or not len(onsets) or onsets[0] < EARLIEST_REACTION \
                or back[onsets[0]:].sum() < 0.3 * size * 1000:
            results.append(None)
            continue
        path = np.cumsum(back[onsets[0]:])
        half = onsets[0] + int(np.argmax(path >= path.max() / 2))
        results.append((int(onsets[0]), half - (push - start).mean()))
    return results


def delay_summary(step, config):
    results = reactions(step)
    used = [result for result in results if result is not None]
    if len(used) < MIN_REACTIONS:
        return [f"timedelay         유효한 반응이 {len(used)}/{len(results)}번이라 계산하지 않음 ({MIN_REACTIONS}번 이상 필요)"]
    onset, half = np.array(used).T
    middle = int(np.floor(np.median(onset) + 0.5))
    low, high = np.percentile(onset, [10, 90])
    counts = ", ".join(f"{value:.0f} step {count}번" for value, count in zip(*np.unique(onset, return_counts=True)))
    return [f"timedelay         중앙값 {np.median(onset):g} step ({np.median(onset) / config['control_hz'] * 1000:.0f} ms), "
            f"가운데 80% {low:.0f}~{high:.0f} step, 유효 {len(used)}/{len(results)}번",
            f"  밀기 시작부터 사람이 되돌리기 시작할 때까지: {counts}",
            f"  밀기의 중간부터 되돌린 동작의 중간까지: 중앙값 {np.median(half):.1f} step",
            f"  추천 설정       learning.correction_steps: [{middle - 1}, {middle + 1}]"]


def summary(session):
    signals = load_signals(session)
    config = yaml.safe_load((session / "config.yaml").read_text())
    lines = [f"세션              {session.name}",
             f"설정              {config['control_hz']:g} Hz, {config.get('action_space', 'eef')}, residual {config['residual']}"]

    if len(signals.get("command", {}).get("t", [])) > 1:
        rate = message_rate(signals["command"]["t"])
        lines.append(f"GELLO 수신 주기   {rate['hz']:.1f} Hz, 최대 공백 {rate['max_gap_ms']:.0f} ms"
                     f", {LONG_GAP_MS} ms 초과 {rate['long_gaps']}번")
    if "state" in signals:
        mismatch = ee_model_mismatch_mm(signals["state"])
        lines.append(f"EE 모델 차이      최대 {mismatch:.2f} mm (1 mm를 크게 넘으면 Jacobian 기준점 확인)")
    if "step" not in signals or "applied" not in signals:
        return lines + ["추종 구간이 없어 손떨림과 추종 오차는 계산하지 않았습니다."]

    step = signals["step"]
    lines.append(f"추종 시간         {len(step['t']) / config['control_hz']:.0f}초")
    still = stillest_window(step["t"], np.linalg.norm(step["human"][:, :3], axis=1) * 1000)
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
    lines.append(f"residual 누적     최대 {np.linalg.norm(step['offset'], axis=1).max() * 1000:.0f} mm, "
                 f"{np.degrees(np.linalg.norm(step['turn'], axis=1).max()):.0f}도")
    lines.append(f"사람이 조종한 시간 {steering(step, config).mean():.0%} "
                 f"({config['steering']['moving_mm']:g} mm 또는 {config['steering']['moving_deg']:g}도/step 초과, 방아쇠 포함)")
    if config.get("mode") == "probe":
        lines += probe_summary(signals)
    if config.get("mode") == "delay":
        lines += delay_summary(step, config)
    if config.get("mode") in ("policy", "learn"):
        lines += policy_summary(session, step)
        lines.append(steering_per_grasp(step, config))
    if config.get("mode") == "learn":
        lines += learning_summary(session)
    return lines


def save_report(session, folder=REPORTS):
    """Print the summary and keep it in a folder that is tracked by git."""
    text = "\n".join(summary(session))
    folder.mkdir(exist_ok=True)
    path = folder / f"{session.name}.txt"
    path.write_text(text + "\n")
    print(f"{text}\n저장: {path}", flush=True)
    mode = yaml.safe_load((session / "config.yaml").read_text()).get("mode")
    if mode in ("probe", "delay", "policy", "learn"):
        raw = (session / "signals.jsonl").read_bytes()
        if mode == "learn":    # Long session: only the control steps and the learning curve
            raw = b"".join(line for line in raw.splitlines(keepends=True) if b'"kind": "step"' in line)
            raw += (session / "learner.jsonl").read_bytes()
        (folder / f"{session.name}.jsonl.gz").write_bytes(gzip.compress(raw))

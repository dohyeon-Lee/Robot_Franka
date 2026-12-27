"""Cameras, GELLO alignment and following state. Only displays; never commands the robot."""
import argparse
import io
import json
import math
from pathlib import Path
import time
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

REFRESH_MS = 50
CAMERAS = {"wrist_left": "손목 카메라", "side_view_1_left": "외부 카메라"}
FONT = "Noto Sans CJK KR"
BACKGROUND, TEXT, MUTED = "#f3f5f7", "#17212b", "#607080"
NEUTRAL, GOOD, BAD = ("#e2e8ee", MUTED), ("#d3f9d8", "#2b8a3e"), ("#ffe3e3", "#c92a2a")

# phase: (title, what to do next)
GUIDE = {
    "preparing": ("준비 중", "로봇이 HOME으로 이동하고 GELLO를 연결합니다. GELLO를 HOME 근처에서 받쳐주세요."),
    "waiting": ("준비 중", "로봇 상태를 기다리고 있습니다."),
    "ready": ("시작 대기", "GELLO를 로봇 자세에 맞추고 record 버튼을 누르면 시작합니다."),
    "starting": ("시작 중", "추종을 켜고 있습니다."),
    "following": ("추종 중", "record 버튼을 다시 누르면 멈추고 HOME으로 돌아갑니다."),
    "stopping": ("멈추는 중", "추종을 끄고 있습니다."),
    "homing": ("HOME 이동 중", "도착할 때까지 record 입력은 무시됩니다."),
    "finalizing": ("종료 중", "추종을 끄고 연결을 정리합니다."),
    "closed": ("종료 완료", ""),
    "error": ("오류로 중단", "원인을 확인한 뒤 창을 닫고 다시 실행하세요."),
}


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def current_phase(launcher, flow):
    """The launcher knows about start-up and exit; the flow knows everything in between."""
    phase = launcher.get("phase", "preparing")
    return flow.get("phase", "waiting") if phase == "running" else phase


def joint_alignment(flow, now_ns):
    """GELLO minus robot per joint (rad) and the start limit, or None when data is stale."""
    alignment = flow.get("joint_alignment", {})
    if not alignment.get("fresh") or len(alignment["differences_rad"]) != 7:
        return None
    if now_ns - alignment["monotonic_ns"] > alignment["max_age_s"] * 1e9:
        return None
    return alignment["differences_rad"], alignment["limit_rad"]


class Window:
    def __init__(self, session):
        self.session = session
        self.offset_mm = 0.0      # How far the residual has moved the hand away from GELLO
        self.turn_deg = 0.0       # And turned it
        self.closed = False
        self.changed_by = ""      # Who changed the gripper last
        self.frames = {}          # camera: (receive time, JPEG bytes)
        self.photos = {}          # Tk needs a live reference to each displayed image
        self.drawn = {}           # camera: (receive time, panel size) already on screen
        self.record_pressed = -math.inf
        self.closing = False
        self.phase = "preparing"
        self.root = tk.Tk()
        self.build()

    # --- Layout ---

    def build(self):
        self.root.title("teleassist")
        self.root.geometry("1280x820")
        self.root.configure(bg=BACKGROUND)
        self.root.attributes("-fullscreen", True)
        self.root.bind("<Escape>", lambda event: self.root.attributes("-fullscreen", False))
        self.root.protocol("WM_DELETE_WINDOW", self.request_exit)
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background=BACKGROUND)
        style.configure("TLabel", background=BACKGROUND, foreground=TEXT, font=(FONT, 12))
        style.configure("Title.TLabel", font=(FONT, 22, "bold"))
        style.configure("TButton", font=(FONT, 12), padding=(18, 10))

        body = ttk.Frame(self.root, padding=24)
        body.pack(fill="both", expand=True)
        self.build_header(body)
        self.build_footer(body)
        self.build_alignment(body)
        self.build_cameras(body)

    def build_header(self, body):
        self.title = ttk.Label(body, style="Title.TLabel")
        self.title.pack(anchor="w")
        self.guide = ttk.Label(body)
        self.guide.pack(anchor="w", pady=(4, 0))
        self.notice = ttk.Label(body, foreground="#1971c2", font=(FONT, 14, "bold"))
        self.notice.pack(anchor="w", pady=(4, 0))
        self.error = ttk.Label(body, foreground=BAD[1], wraplength=1200)
        self.error.pack(anchor="w", pady=(4, 12))

    def build_cameras(self, body):
        views = ttk.Frame(body)
        views.pack(fill="both", expand=True)
        views.rowconfigure(1, weight=1)
        self.panels, self.captions = {}, {}
        for column, (camera, name) in enumerate(CAMERAS.items()):
            views.columnconfigure(column, weight=1, uniform="camera")
            caption = ttk.Label(views, text=name)
            caption.grid(row=0, column=column, sticky="w", pady=(0, 6))
            panel = tk.Label(views, text="영상 대기", bg=TEXT, fg="white", font=(FONT, 13), width=1, height=1)
            panel.grid(row=1, column=column, sticky="nsew", padx=(0, 6) if column == 0 else (6, 0))
            self.panels[camera], self.captions[camera] = panel, caption

    def build_alignment(self, body):
        frame = ttk.Frame(body)
        frame.pack(side="bottom", fill="x", pady=(16, 16))
        self.alignment = ttk.Label(frame)
        self.alignment.pack(anchor="w", pady=(0, 6))
        row = ttk.Frame(frame)
        row.pack(fill="x")
        self.joints = []
        for joint in range(7):
            row.columnconfigure(joint, weight=1, uniform="joint")
            badge = tk.Label(row, font=(FONT, 13, "bold"), pady=6)
            badge.grid(row=0, column=joint, sticky="ew", padx=(0, 6 if joint < 6 else 0))
            self.joints.append(badge)

    def build_footer(self, body):
        footer = ttk.Frame(body)
        footer.pack(side="bottom", fill="x")
        self.record = tk.Label(footer, text="RECORD 버튼", font=(FONT, 12, "bold"), padx=16, pady=8)
        self.record.pack(side="left")
        self.offset = ttk.Label(footer)
        self.offset.pack(side="left", padx=16)
        self.exit_button = ttk.Button(footer, text="종료", command=self.request_exit)
        self.exit_button.pack(side="right")

    # --- Inputs ---

    def on_image(self, camera, msg):
        self.frames[camera] = (time.monotonic(), bytes(msg.data))

    def on_record(self, msg):
        if msg.data:
            self.record_pressed = time.monotonic()

    def request_exit(self):
        if self.phase in ("closed", "error"):
            self.root.destroy()
        elif self.phase != "preparing":
            (self.session / "ui_exit.request").touch()
            self.exit_button.configure(state="disabled", text="종료 중…")

    # --- Display ---

    def refresh(self):
        launcher = read_json(self.session / "ui_state.json")
        flow = read_json(self.session / "episode_flow.json")
        self.phase = current_phase(launcher, flow)
        title, guide = GUIDE[self.phase]
        self.title.configure(text=title, foreground=GOOD[1] if self.phase == "following" else TEXT)
        self.guide.configure(text=guide)
        notices = [self.session / name for name in ("notice.txt", "learner.txt")]
        self.notice.configure(text="\n".join(path.read_text() for path in notices if path.is_file()))
        self.error.configure(text=launcher.get("error") or flow.get("error", ""))
        if self.phase == "preparing":
            self.exit_button.configure(state="disabled")
        elif not (self.session / "ui_exit.request").exists() or self.phase == "error":
            self.exit_button.configure(state="normal", text="종료")

        self.show_alignment(joint_alignment(flow, time.monotonic_ns()))
        self.show_record_button()
        self.show_offset()
        for camera in CAMERAS:
            self.show_camera(camera)
        if self.phase == "closed" and not self.closing:
            self.closing = True
            self.root.after(1000, self.root.destroy)

    def show_alignment(self, alignment):
        if alignment is None:
            self.alignment.configure(text="GELLO 자세 확인 · 수신 대기")
            for number, badge in enumerate(self.joints, 1):
                badge.configure(text=f"J{number}\n—", bg=NEUTRAL[0], fg=NEUTRAL[1])
            return
        differences, limit = alignment
        outside = []
        for number, (badge, difference) in enumerate(zip(self.joints, differences), 1):
            aligned = abs(difference) <= limit
            background, foreground = GOOD if aligned else BAD
            badge.configure(text=f"J{number}\n{math.degrees(difference):+.1f}°", bg=background, fg=foreground)
            if not aligned:
                outside.append(f"J{number}")
        summary = f"맞춰야 할 관절: {', '.join(outside)}" if outside else "모든 관절이 맞았습니다"
        self.alignment.configure(
            text=f"GELLO 자세 확인 · {summary}   (GELLO − 로봇, 허용 ±{math.degrees(limit):.1f}°)")

    def show_record_button(self):
        pressed = time.monotonic() - self.record_pressed < 1.5
        self.record.configure(bg="#1971c2" if pressed else NEUTRAL[0], fg="white" if pressed else TEXT)

    def show_offset(self):
        if self.phase != "following":
            self.offset.configure(text="")
            return
        gripper = "닫힘" if self.closed else "열림"
        by = f" ({self.changed_by})" if self.changed_by else ""
        self.offset.configure(text=f"보정 누적 {self.offset_mm:.0f} mm · {self.turn_deg:.0f}°   그리퍼: {gripper}{by}")

    def on_observation(self, observation):
        self.offset_mm = math.hypot(*observation["offset"]) * 1000
        self.turn_deg = math.degrees(math.hypot(*observation["turn"]))
        self.closed = observation["closed"][0] > 0.5
        if observation["step"][0] == 0:
            self.changed_by = ""
        self.changed_by = {1: "사람", 2: "policy"}.get(int(observation["changed_by"][0]), self.changed_by)

    def show_camera(self, camera):
        if camera not in self.frames:
            return
        received, jpeg = self.frames[camera]
        age = time.monotonic() - received
        self.captions[camera].configure(
            text=CAMERAS[camera] + (f" · 영상 끊김 {age:.0f}초" if age > 1 else ""))
        panel = self.panels[camera]
        size = (panel.winfo_width(), panel.winfo_height())
        if min(size) < 10 or self.drawn.get(camera) == (received, size):
            return
        self.drawn[camera] = (received, size)
        image = Image.open(io.BytesIO(jpeg))
        image.draft("RGB", size)    # Faster JPEG decoding at reduced size
        image.thumbnail(size)
        self.photos[camera] = ImageTk.PhotoImage(image)
        panel.configure(image=self.photos[camera], text="")

    def run(self, poll=lambda: None):
        def tick():
            poll()
            self.refresh()
            self.root.after(REFRESH_MS, tick)
        tick()
        self.root.mainloop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", type=Path, required=True)
    args = parser.parse_args()
    window = Window(args.session)

    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CompressedImage
    from std_msgs.msg import Bool, Float64MultiArray
    from observation import OBSERVATION_TOPIC, unpack

    rclpy.init(args=[])
    node = rclpy.create_node("teleassist_ui")
    latest_only = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    for camera in CAMERAS:
        node.create_subscription(CompressedImage, f"/droid_ros/camera/{camera}/image_raw/compressed",
                                 lambda msg, camera=camera: window.on_image(camera, msg), latest_only)
    node.create_subscription(Bool, "/gello/switch/record", window.on_record, 10)

    node.create_subscription(Float64MultiArray, OBSERVATION_TOPIC,
                             lambda msg: window.on_observation(unpack(msg.data)), 1)

    def receive():
        for _ in range(8):
            rclpy.spin_once(node, timeout_sec=0)
    window.run(poll=receive)


if __name__ == "__main__":
    main()

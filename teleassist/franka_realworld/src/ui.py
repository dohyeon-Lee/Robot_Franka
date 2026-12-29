"""Cameras, GELLO alignment and following state. Controls learning only, never commands the robot."""
import argparse
import json
import math
from pathlib import Path
import time
import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageTk

from wrist_image import HEIGHT, WIDTH, IMAGE_TOPIC, decode_wrist, policy_pixels

REFRESH_MS = 50
VIEWS = {"color": "Wrist camera · Color", "input": f"Policy input · Center crop · RGB · {WIDTH} × {HEIGHT}"}
FONT = "DejaVu Sans"
BACKGROUND, TEXT, MUTED = "#f3f5f7", "#17212b", "#607080"
NEUTRAL, GOOD, BAD = ("#e2e8ee", MUTED), ("#d3f9d8", "#2b8a3e"), ("#ffe3e3", "#c92a2a")

# phase: (title, what to do next)
GUIDE = {
    "preparing": ("Preparing", "The robot is moving HOME. Support GELLO near its HOME pose."),
    "waiting": ("Waiting", "Waiting for robot state."),
    "ready": ("Ready", "Align GELLO with the robot, then press RECORD to start."),
    "starting": ("Starting", "Enabling following."),
    "following": ("Following", "Press RECORD to stop and return HOME."),
    "stopping": ("Stopping", "Disabling following."),
    "homing": ("Moving HOME", "RECORD is disabled until the robot reaches HOME."),
    "finalizing": ("Exiting", "Stopping following and closing connections."),
    "closed": ("Session closed", ""),
    "error": ("Session error", "Check the error and the session logs before restarting."),
}


def error_summary(message):
    if not message or not message.strip():
        return ""
    if "StatusCode.UNAVAILABLE" in message and "GetRobotState" in message:
        return "Cannot read robot state. The NUC controller connection is unavailable."
    if any("\uac00" <= char <= "\ud7a3" for char in message):
        return "See the terminal and session logs for the full error."
    if len(message) > 300 or message.count("\n") > 2:
        return message.strip().splitlines()[-1][:240] + "\nSee the session logs for details."
    return message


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


def learning_dialog(runs, fresh):
    """Return the selected run name, or None if the operator cancels."""
    root = tk.Tk()
    root.title("Teleassist · Learning")
    root.configure(bg=BACKGROUND)
    root.resizable(False, False)
    root.option_add("*Font", (FONT, 11))
    box = tk.Frame(root, bg=BACKGROUND, padx=28, pady=24)
    box.pack()
    selected = None

    def choose(name=None):
        nonlocal selected
        selected = name
        root.destroy()

    def label(text, color=TEXT, size=11):
        tk.Label(box, text=text, bg=BACKGROUND, fg=color, font=(FONT, size),
                 anchor="w", justify="left").pack(fill="x", pady=4)

    label("Choose a training run", size=19)
    label("Continue with saved weights and data, or resume data collection.", MUTED)
    options = {f"{name}   ({kind})": name for name, kind in runs.items()}
    menu = ttk.Combobox(box, state="readonly", values=list(options), width=54)
    menu.pack(fill="x", pady=6)
    if options:
        menu.current(0)
    else:
        menu.set("No training runs available")
        menu.configure(state="disabled")
    ttk.Button(box, text="Continue Learning", command=lambda: choose(options[menu.get()]),
               state="normal" if options else "disabled", padding=9).pack(fill="x")
    ttk.Separator(box).pack(fill="x", pady=16)
    label("Start with new weights and an empty dataset. Existing runs are kept.", MUTED)
    label(f"New run: {fresh}")
    ttk.Button(box, text="Retrain from Scratch", command=lambda: choose(fresh),
               padding=9).pack(fill="x", pady=6)
    label("Both options start preflight and then move the robot HOME.", BAD[1])
    label("A resumed policy can move the arm and gripper as soon as following starts.", BAD[1], 10)
    ttk.Button(box, text="Cancel", command=choose, padding=6).pack(anchor="e", pady=(10, 0))
    root.bind("<Escape>", lambda event: choose())
    root.protocol("WM_DELETE_WINDOW", choose)
    root.mainloop()
    return selected


class Window:
    def __init__(self, session):
        self.session = session
        self.offset_mm = 0.0      # How far the residual has moved the hand away from GELLO
        self.turn_deg = 0.0       # And turned it
        self.closed = False
        self.changed_by = ""      # Who changed the gripper last
        self.frame = None
        self.photos = {}          # Tk needs a live reference to each displayed image
        self.drawn = None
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
        body.bind("<Configure>", self.wrap_header)

    def wrap_header(self, event):
        for label in (self.guide, self.notice, self.error):
            label.configure(wraplength=max(100, event.width - 56))

    def build_cameras(self, body):
        views = ttk.Frame(body)
        views.pack(fill="both", expand=True)
        views.rowconfigure(1, weight=1)
        self.panels, self.captions = {}, {}
        for column, (camera, name) in enumerate(VIEWS.items()):
            views.columnconfigure(column, weight=1, uniform="camera")
            caption = ttk.Label(views, text=name)
            caption.grid(row=0, column=column, sticky="w", pady=(0, 6))
            panel = tk.Label(views, text="Waiting for video", bg=TEXT, fg="white", font=(FONT, 13), width=1, height=1)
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
        self.record = tk.Label(footer, text="RECORD", font=(FONT, 12, "bold"), padx=16, pady=8)
        self.record.pack(side="left")
        self.offset = ttk.Label(footer)
        self.offset.pack(side="left", padx=16)
        self.exit_button = ttk.Button(footer, text="Exit", command=self.request_exit)
        self.exit_button.pack(side="right")
        # Only the learner writes learning_state.json. Other modes have no button.
        self.learning_button = ttk.Button(footer, command=self.toggle_learning)
        self.pause_request = self.session / "pause_learning.request"

    # --- Inputs ---

    def on_image(self, msg):
        self.frame = (time.monotonic(), bytes(msg.data))

    def on_record(self, msg):
        if msg.data:
            self.record_pressed = time.monotonic()

    def toggle_learning(self):
        if self.pause_request.exists():
            self.pause_request.unlink()
        else:
            self.pause_request.touch()
        self.show_learning()

    def show_learning(self):
        state = read_json(self.session / "learning_state.json")
        if not state:
            return
        if not self.learning_button.winfo_manager():
            self.learning_button.pack(side="right", padx=12)
        requested = self.pause_request.exists()
        pending = requested != state["paused"]
        if pending:
            label = "Pausing..." if requested else "Resuming..."
        else:
            label = "Resume Learning" if requested else "Pause Learning"
        exiting = self.phase in ("finalizing", "closed", "error") or (self.session / "ui_exit.request").exists()
        self.learning_button.configure(text=label, state="disabled" if pending or exiting else "normal")

    def request_exit(self):
        if self.phase in ("closed", "error"):
            self.root.destroy()
        elif self.phase != "preparing":
            (self.session / "ui_exit.request").touch()
            self.exit_button.configure(state="disabled", text="Exiting...")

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
        self.error.configure(text=error_summary(launcher.get("error") or flow.get("error", "")))
        if self.phase == "preparing":
            self.exit_button.configure(state="disabled")
        elif not (self.session / "ui_exit.request").exists() or self.phase == "error":
            self.exit_button.configure(state="normal", text="Exit")

        self.show_alignment(joint_alignment(flow, time.monotonic_ns()))
        self.show_learning()
        self.show_record_button()
        self.show_offset()
        self.show_views()
        if self.phase == "closed" and not self.closing:
            self.closing = True
            self.root.after(1000, self.root.destroy)

    def show_alignment(self, alignment):
        if alignment is None:
            self.alignment.configure(text="GELLO alignment - waiting for data")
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
        summary = f"Adjust {', '.join(outside)}" if outside else "All joints aligned"
        self.alignment.configure(
            text=f"GELLO alignment · {summary}   (GELLO - robot, tolerance ±{math.degrees(limit):.1f}°)")

    def show_record_button(self):
        pressed = time.monotonic() - self.record_pressed < 1.5
        self.record.configure(bg="#1971c2" if pressed else NEUTRAL[0], fg="white" if pressed else TEXT)

    def show_offset(self):
        if self.phase != "following":
            self.offset.configure(text="")
            return
        gripper = "closed" if self.closed else "open"
        by = f" ({self.changed_by})" if self.changed_by else ""
        self.offset.configure(text=f"Offset {self.offset_mm:.0f} mm · {self.turn_deg:.0f}°   Gripper {gripper}{by}")

    def on_observation(self, observation):
        self.offset_mm = math.hypot(*observation["offset"]) * 1000
        self.turn_deg = math.degrees(math.hypot(*observation["turn"]))
        self.closed = observation["closed"][0] > 0.5
        if observation["step"][0] == 0:
            self.changed_by = ""
        self.changed_by = {1: "operator", 2: "policy"}.get(int(observation["changed_by"][0]), self.changed_by)

    def show_views(self):
        if self.frame is None:
            return
        received, jpeg = self.frame
        age = time.monotonic() - received
        for key, label in VIEWS.items():
            self.captions[key].configure(text=label + (f" · No video for {age:.0f} s" if age > 1 else ""))
        sizes = {key: (panel.winfo_width(), panel.winfo_height()) for key, panel in self.panels.items()}
        if self.drawn == (received, sizes) or any(min(size) < 10 for size in sizes.values()):
            return
        self.drawn = (received, sizes)
        try:
            wrist = decode_wrist(jpeg)
        except (ValueError, cv2.error):
            for panel in self.panels.values():
                panel.configure(image="", text="Unreadable frame")
            return
        color = Image.fromarray(cv2.cvtColor(wrist, cv2.COLOR_BGR2RGB))
        color.thumbnail(sizes["color"])
        width, height = sizes["input"]
        scale = min(width / WIDTH, height / HEIGHT)
        size = (round(WIDTH * scale), round(HEIGHT * scale))
        preview = Image.fromarray(policy_pixels(wrist)).resize(size, Image.NEAREST)
        for key, image in (("color", color), ("input", preview)):
            self.photos[key] = ImageTk.PhotoImage(image)
            self.panels[key].configure(image=self.photos[key], text="")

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
    node.create_subscription(CompressedImage, IMAGE_TOPIC, window.on_image, latest_only)
    node.create_subscription(Bool, "/gello/switch/record", window.on_record, 10)

    node.create_subscription(Float64MultiArray, OBSERVATION_TOPIC,
                             lambda msg: window.on_observation(unpack(msg.data)), 1)

    def receive():
        for _ in range(8):
            rclpy.spin_once(node, timeout_sec=0)
    window.run(poll=receive)


if __name__ == "__main__":
    main()

"""Check the real policy imports and CUDA computation without starting ROS or moving the robot."""
import argparse
from pathlib import Path
from threading import Thread
import time

import torch

from diffusion import HORIZON
from experience import filenames
from joint_norm import CALIBRATION_STEPS
from observation import state_size, output_size
from learner import BATCH_SIZE, MAX_UPDATES_PER_S
from training import Trainer
from launch import ROOT, load_config
from policy import MIN_UPDATES, Policy, check_settings, choose_device
from policy_node import measure_compute_ms
from wrist_image import HEIGHT, WIDTH


def main():
    device = choose_device()
    print(f"PyTorch {torch.__version__}, policy device: {device}")
    if device != "cuda":
        raise SystemExit("CUDA를 사용할 수 없습니다. 드라이버와 전용 환경을 확인하세요.")
    print(torch.cuda.get_device_name())
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="?", choices=["learn", "policy"])
    parser.add_argument("folder", nargs="?")
    parser.add_argument("--action-space", choices=["eef", "joint", "xyz"])
    args = parser.parse_args()
    config = load_config(ROOT / "config.yaml", args.action_space)
    print(f"Action space: {config['action_space']} · state {state_size(config)} · output {output_size(config)}")
    if args.folder:
        config["learning"]["folder"] = args.folder
    policy = Policy(device, config)
    policy.reload()
    if args.mode == "learn" and config["action_space"] == "joint" and policy.norm is None:
        print(f"Joint normalization needs {CALIBRATION_STEPS} human steps before the first update.")
    print(f"Policy warmup (max of 20): {measure_compute_ms(policy):.1f} ms")
    # Validate the selected checkpoint before HOME. The test never writes weights.
    trainer = Trainer(device, config)
    checkpoint = Path(config["learning"]["folder"]) / filenames(config)[2]
    if args.mode == "learn" and checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        check_settings(saved, config)
        trainer.load_state_dict(saved["trainer"])
        if config["action_space"] == "joint" and (policy.norm is None or policy.norm.tolist() != saved.get("joint_norm")):
            raise ValueError("Actor and learner joint statistics do not match")
        if policy.updates != trainer.updates or not torch.equal(policy.flat, trainer.flat):
            raise ValueError("Policy and learner checkpoints do not match")
    batch = {"rgb": torch.randint(256, (BATCH_SIZE, HEIGHT, WIDTH, 3), dtype=torch.uint8, device=device),
             "state": torch.randn(BATCH_SIZE, state_size(config), device=device),
             "wanted": torch.rand(BATCH_SIZE, HORIZON, output_size(config), device=device) * 2 - 1}
    for _ in range(3):    # The first ones are slow
        metrics = trainer.update(batch)
    torch.cuda.synchronize()
    seconds = []    # Per update

    def train(count=20):
        start = time.monotonic()
        for _ in range(count):
            trainer.update(batch)
        torch.cuda.synchronize()
        seconds.append((time.monotonic() - start) / count)

    training = Thread(target=train)
    training.start()
    busy_ms = measure_compute_ms(policy)
    training.join()
    rate = min(MAX_UPDATES_PER_S, 1 / seconds[0])
    print(f"Policy while training (max of 20): {busy_ms:.1f} ms · update {seconds[0] * 1000:.0f} ms, "
          f"about {rate:.1f} per second · {MIN_UPDATES} updates take about {MIN_UPDATES / rate:.0f} s after data collection · "
          f"GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    if not torch.isfinite(metrics["imitation_loss"]):
        raise RuntimeError("CUDA 학습 검사에서 유효하지 않은 손실이 발생했습니다.")
    print("CUDA inference and training OK")


if __name__ == "__main__":
    main()

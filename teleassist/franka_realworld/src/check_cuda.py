"""Check the real policy imports and CUDA computation without starting ROS or moving the robot."""
import argparse
from pathlib import Path

import torch

from experience import filenames
from observation import state_size, output_size
from learner import BATCH_SIZE
from training import Trainer
from launch import ROOT, load_config
from policy import Policy, check_settings, choose_device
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
    print(f"Policy warmup (max of 20): {measure_compute_ms(policy):.1f} ms")
    # Validate the selected checkpoint before HOME. The test never writes weights.
    trainer = Trainer(device, config)
    checkpoint = Path(config["learning"]["folder"]) / filenames(config)[2]
    if args.mode == "learn" and checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        check_settings(saved, config)
        trainer.load_state_dict(saved["trainer"])
        if policy.updates != trainer.updates or not torch.equal(policy.flat, trainer.flat):
            raise ValueError("Policy and learner checkpoints do not match")
    batch = {"rgb": torch.randint(256, (BATCH_SIZE, HEIGHT, WIDTH, 3), dtype=torch.uint8, device=device),
             "state": torch.randn(BATCH_SIZE, state_size(config), device=device),
             "wanted": torch.randn(BATCH_SIZE, output_size(config), device=device)}
    metrics = trainer.update(batch)
    if not torch.isfinite(metrics["imitation_loss"]):
        raise RuntimeError("CUDA 학습 검사에서 유효하지 않은 손실이 발생했습니다.")
    torch.cuda.synchronize()
    print("CUDA inference and training OK")


if __name__ == "__main__":
    main()

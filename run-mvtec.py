import argparse
import os
import subprocess
import sys


def run(command, gpu_id):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    print("Running:", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, env=env, check=True)


parser = argparse.ArgumentParser()
parser.add_argument("--data_path", required=True, type=str)
parser.add_argument("--adaptive_mask", action="store_true")
parser.add_argument("--gpu_id", type=int, default=0)
parser.add_argument("--batch_size", type=int, default=1)
parser.add_argument("--num_samples", type=int, default=500)
parser.add_argument("--mask_steps", type=int, default=5000)
opt = parser.parse_args()

root_dir = os.path.abspath(opt.data_path)
base_configs = [
    "configs/latent-diffusion/txt2img-1p4B-finetune.yaml",
    "configs/latent-diffusion/anomalydiffusion-8gb.yaml",
]

for sample_name in sorted(os.listdir(root_dir)):
    sample_dir = os.path.join(root_dir, sample_name)
    test_dir = os.path.join(sample_dir, "test")
    if not os.path.isdir(test_dir):
        continue
    for anomaly_name in sorted(os.listdir(test_dir)):
        if anomaly_name == "good" or not os.path.isdir(os.path.join(test_dir, anomaly_name)):
            continue
        run([
            sys.executable, "train_mask.py",
            "--mvtec_path", root_dir,
            "--base", *base_configs,
            "-t",
            "--low_vram",
            "--no-test", "True",
            "--actual_resume", "models/ldm/text2img-large/model.ckpt",
            "-n", "mask",
            "--gpus", "0,",
            "--init_word", "crack",
            "--sample_name", sample_name,
            "--anomaly_name", anomaly_name,
            "--max_steps_override", str(opt.mask_steps),
        ], opt.gpu_id)
        run([
            sys.executable, "generate_mask.py",
            "--data_root", root_dir,
            "--sample_name", sample_name,
            "--anomaly_name", anomaly_name,
            "--batch_size", str(opt.batch_size),
            "--num_samples", str(opt.num_samples),
        ], opt.gpu_id)
        generation_command = [
            sys.executable, "generate_with_mask.py",
            "--data_root", root_dir,
            "--sample_name", sample_name,
            "--anomaly_name", anomaly_name,
            "--batch_size", str(opt.batch_size),
            "--num_samples", str(opt.num_samples),
        ]
        if opt.adaptive_mask:
            generation_command.append("--adaptive_mask")
        run(generation_command, opt.gpu_id)

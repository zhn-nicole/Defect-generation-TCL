import os

# ============================================================
# 关键：必须在 import torch 之前指定物理 GPU 4
# ============================================================
PHYSICAL_GPU_ID = 2
os.environ["CUDA_VISIBLE_DEVICES"] = str(PHYSICAL_GPU_ID)

import subprocess
import time
import torch


# ============================================================
# 配置
# ============================================================
# python -u compute_epoch180.py
# GPU 空闲超过 50% 才开始占用
MIN_FREE_RATIO = 0.4

# 最终本进程占总显存约 50%
TARGET_RATIO = 0.6

# 每块申请 128 MiB，降低 OOM 风险
BLOCK_MB = 128

# 每 2 秒检测一次
CHECK_INTERVAL = 2

# 至少预留 1 GiB，避免把 GPU 顶满
SAFETY_MARGIN_MB = 1024


def get_gpu_memory(gpu_id):
    """
    通过 nvidia-smi 查询物理 GPU 的显存状态。
    gpu_id 是 nvidia-smi 中显示的真实 GPU 编号。
    """
    output = subprocess.check_output(
        [
            "nvidia-smi",
            f"--id={gpu_id}",
            "--query-gpu=memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()

    total_mb, used_mb, free_mb = [
        int(x.strip()) for x in output.split(",")
    ]

    return total_mb, used_mb, free_mb


print("=" * 65)
print(f"监控物理 GPU {PHYSICAL_GPU_ID}")
print(
    f"当空闲显存 > {MIN_FREE_RATIO * 100:.0f}% 时开始占位"
)
print(
    f"目标：本进程占 GPU 总显存约 {TARGET_RATIO * 100:.0f}%"
)
print(f"检测间隔：{CHECK_INTERVAL} 秒")
print("没有足够显存时不会退出，会一直等待")
print("Ctrl+C 可随时停止")
print("=" * 65)


# ============================================================
# 第一阶段：一直等待
# ============================================================

try:
    while True:

        try:
            total_mb, used_mb, free_mb = get_gpu_memory(
                PHYSICAL_GPU_ID
            )

            free_ratio = free_mb / total_mb

            print(
                f"\rGPU {PHYSICAL_GPU_ID} | "
                f"已用 {used_mb / 1024:.2f} GiB | "
                f"空闲 {free_mb / 1024:.2f} GiB | "
                f"空闲 {free_ratio * 100:.1f}% | "
                f"等待 > {MIN_FREE_RATIO * 100:.0f}%",
                end="",
                flush=True,
            )

            if free_ratio > MIN_FREE_RATIO:
                print()
                print()
                print(
                    f"检测到 GPU {PHYSICAL_GPU_ID} 空闲 "
                    f"{free_ratio * 100:.1f}%"
                )
                print("满足条件，准备开始占用。")
                break

        except subprocess.CalledProcessError as e:
            print(f"\nnvidia-smi 查询失败：{e}")
            print("继续等待...")

        time.sleep(CHECK_INTERVAL)

except KeyboardInterrupt:
    print("\n用户取消监控。")
    raise SystemExit


# ============================================================
# 第二阶段：PyTorch 初始化
#
# 注意：
# CUDA_VISIBLE_DEVICES=4 后：
#
# 物理 GPU 4 -> PyTorch cuda:0
#
# 所以这里必须使用 cuda:0
# ============================================================

if not torch.cuda.is_available():
    raise RuntimeError("PyTorch 检测不到 CUDA")

DEVICE = torch.device("cuda:0")

print()
print(f"CUDA_VISIBLE_DEVICES = {os.environ['CUDA_VISIBLE_DEVICES']}")
print(f"PyTorch 可见 GPU 数量 = {torch.cuda.device_count()}")
print(f"PyTorch cuda:0 = {torch.cuda.get_device_name(0)}")
print(
    f"物理 GPU {PHYSICAL_GPU_ID} "
    f"在本程序中对应 cuda:0"
)


# ============================================================
# 第三阶段：计算目标
# ============================================================

target_mb = int(total_mb * TARGET_RATIO)

print()
print(
    f"GPU 总显存：{total_mb} MiB "
    f"≈ {total_mb / 1024:.2f} GiB"
)

print(
    f"目标申请：{target_mb} MiB "
    f"≈ {target_mb / 1024:.2f} GiB"
)


# ============================================================
# 第四阶段：逐块申请
# ============================================================

blocks = []

# float32 = 4 bytes
elements_per_block = BLOCK_MB * 1024 * 1024 // 4

allocated_mb = 0


while allocated_mb + BLOCK_MB <= target_mb:

    try:
        # 每次申请前重新检查物理 GPU 4
        _, _, current_free_mb = get_gpu_memory(
            PHYSICAL_GPU_ID
        )

        # 如果申请过程中突然有人开始占显存，
        # 不要硬抢到 OOM
        if current_free_mb <= BLOCK_MB + SAFETY_MARGIN_MB:

            print()
            print(
                "当前剩余显存不足以安全继续申请，"
                "暂停申请。"
            )
            break

        block = torch.empty(
            elements_per_block,
            dtype=torch.float32,
            device=DEVICE,
        )

        # 写入一下，确保显存实际提交
        block.fill_(1.0)

        blocks.append(block)

        allocated_mb += BLOCK_MB

        print(
            f"\r本进程已申请约 "
            f"{allocated_mb / 1024:.2f} GiB "
            f"({allocated_mb / total_mb * 100:.1f}%)",
            end="",
            flush=True,
        )

    except torch.cuda.OutOfMemoryError:

        print()
        print(
            "申请过程中出现 CUDA OOM。"
        )

        # 清掉 PyTorch 的未使用缓存，但保留 blocks
        torch.cuda.empty_cache()

        print(
            "已经成功申请的显存继续保留，程序不会退出。"
        )

        break


torch.cuda.synchronize()


# ============================================================
# 显示最终状态
# ============================================================

_, final_used_mb, final_free_mb = get_gpu_memory(
    PHYSICAL_GPU_ID
)

print()
print()
print("=" * 65)
print(f"物理 GPU {PHYSICAL_GPU_ID} 占位完成")

print(
    f"本进程申请："
    f"{allocated_mb / 1024:.2f} GiB"
)

print(
    f"GPU 当前总使用："
    f"{final_used_mb / 1024:.2f} GiB"
)

print(
    f"GPU 当前剩余："
    f"{final_free_mb / 1024:.2f} GiB"
)

print()
print("程序正在保持显存。")
print("按 Ctrl+C 退出并释放显存。")
print("=" * 65)


# ============================================================
# 第五阶段：保持进程
# ============================================================

try:
    while True:
        time.sleep(3600)

except KeyboardInterrupt:
    print()
    print("收到 Ctrl+C。")
    print("程序退出，PyTorch 占用的 GPU 显存将释放。")
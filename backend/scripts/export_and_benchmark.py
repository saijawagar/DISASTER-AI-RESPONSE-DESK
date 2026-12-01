"""
Export models to ONNX, generate NVIDIA Jetson TensorRT build command,
and benchmark FPS, latency, and memory on the ACTUAL local hardware.
"""

import argparse
import os
import platform
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from train_floodnet_seg import CompactUNet


def export_floodnet_onnx(out_onnx: Path, img_size: int = 256) -> Path:
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    model = CompactUNet(num_classes=10).eval()
    dummy = torch.randn(1, 3, img_size, img_size)
    torch.onnx.export(
        model,
        dummy,
        str(out_onnx),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    return out_onnx


def benchmark_pytorch_cpu(img_size: int = 256, warmup: int = 3, iters: int = 20) -> dict[str, object]:
    model = CompactUNet(num_classes=10).eval()
    sample = torch.randn(1, 3, img_size, img_size)
    proc = psutil.Process(os.getpid())

    with torch.no_grad():
        for _ in range(warmup):
            _ = model(sample)

        latencies_ms: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = model(sample)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)

    return {
        "hardware": f"{platform.machine()} / {os.cpu_count()} CPU cores / PyTorch {torch.__version__}",
        "note": "Measured on local CPU; NOT measured on NVIDIA Jetson.",
        "input_shape": [1, 3, img_size, img_size],
        "iterations": iters,
        "mean_latency_ms": round(mean_ms, 2),
        "p95_latency_ms": round(p95_ms, 2),
        "fps": round(fps, 2),
        "rss_memory_mb": round(rss_mb, 2),
    }


def jetson_tensorrt_command(onnx_path: Path, engine_path: Path) -> str:
    return (
        f"/usr/src/tensorrt/bin/trtexec --onnx={onnx_path} "
        f"--saveEngine={engine_path} --fp16 --workspace=1024"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ONNX & benchmark local inference")
    parser.add_argument("--out-onnx", type=Path, default=Path("outputs/floodnet_unet.onnx"))
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--iters", type=int, default=15)
    args = parser.parse_args()

    onnx_file = export_floodnet_onnx(args.out_onnx, img_size=args.img_size)
    bench = benchmark_pytorch_cpu(img_size=args.img_size, iters=args.iters)
    trt_cmd = jetson_tensorrt_command(onnx_file, onnx_file.with_suffix(".engine"))

    print("ONNX exported:", onnx_file)
    print("Local Hardware Benchmark:", bench)
    print("NVIDIA Jetson TensorRT Conversion Command (run on Jetson hardware):")
    print(" ", trt_cmd)


if __name__ == "__main__":
    main()

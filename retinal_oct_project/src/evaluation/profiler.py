"""Latency, throughput, parameter count, and GPU VRAM profiler."""

import time
from typing import Dict
import numpy as np
import torch


def profile_model_inference(
    model: torch.nn.Module,
    input_shape=(1, 3, 224, 224),
    device: torch.device = torch.device("cpu"),
    warmup: int = 15,
    runs: int = 100,
) -> Dict[str, float]:
    """Measure P50/P95/P99 latency (ms), FPS, parameters, and peak CUDA VRAM."""
    model = model.to(device)
    model.eval()
    dummy = torch.randn(*input_shape, device=device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        latencies_ms = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = model(dummy)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

    arr = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    result = {
        "total_parameters": int(total_params),
        "trainable_parameters": int(trainable_params),
        "mean_latency_ms": mean_ms,
        "std_latency_ms": float(np.std(arr)),
        "p50_latency_ms": float(np.percentile(arr, 50)),
        "p95_latency_ms": float(np.percentile(arr, 95)),
        "p99_latency_ms": float(np.percentile(arr, 99)),
        "throughput_fps": float(1000.0 / max(mean_ms, 1e-6)),
    }
    if device.type == "cuda":
        result["peak_vram_mb"] = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
    else:
        result["peak_vram_mb"] = 0.0
    return result

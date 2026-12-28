import os
from typing import Optional

import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None


def is_npu_available() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available()


def is_cuda_available() -> bool:
    return torch.cuda.is_available()


def get_backend_type() -> str:
    if is_npu_available():
        return "npu"
    if is_cuda_available():
        return "cuda"
    return "cpu"


def get_dist_backend() -> str:
    backend = get_backend_type()
    if backend == "npu":
        return "hccl"
    if backend == "cuda":
        return "nccl"
    return "gloo"


def get_device(rank: int = 0, requested: Optional[str] = None) -> str:
    if requested and requested != "auto":
        return requested
    backend = get_backend_type()
    if backend == "npu":
        count = torch.npu.device_count()
        idx = rank if rank < count else 0
        return f"npu:{idx}"
    if backend == "cuda":
        count = torch.cuda.device_count()
        idx = rank if rank < count else 0
        return f"cuda:{idx}"
    return "cpu"


def set_device(device_str: str) -> None:
    if device_str.startswith("npu") and is_npu_available():
        torch.npu.set_device(device_str)
    elif device_str.startswith("cuda") and is_cuda_available():
        torch.cuda.set_device(device_str)


def empty_cache() -> None:
    backend = get_backend_type()
    if backend == "npu":
        torch.npu.empty_cache()
    elif backend == "cuda":
        torch.cuda.empty_cache()


def synchronize() -> None:
    backend = get_backend_type()
    if backend == "npu":
        torch.npu.synchronize()
    elif backend == "cuda":
        torch.cuda.synchronize()


def configure_backends() -> None:
    if is_cuda_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def resolve_attn_implementation(requested: Optional[str]) -> Optional[str]:
    if requested is None:
        return None
    if requested == "flash_attention_2":
        if get_backend_type() != "cuda":
            print("[device_utils] Non-CUDA backend detected; switching attn_implementation from flash_attention_2 to sdpa.")
            return "sdpa"
        try:
            import flash_attn  # noqa: F401
        except ImportError:
            print("[device_utils] flash_attn not installed; switching attn_implementation from flash_attention_2 to sdpa.")
            return "sdpa"
    return requested


def should_init_dist() -> bool:
    return (
        "RANK" in os.environ
        and "WORLD_SIZE" in os.environ
        and int(os.environ.get("WORLD_SIZE", "1")) > 1
    )

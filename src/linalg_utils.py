import torch
from torch import Tensor


__all__ = ["inv_sym"]


def inv_sym(X: Tensor) -> Tensor:
    """
    Stable inversion of symmetric positive-definite matrices across CUDA, Ascend NPU, and CPU.
    On Ascend NPU, cholesky_inverse is not natively supported on-device and falls back to CPU
    with C++ warnings; running the inversion explicitly on CPU avoids repeated fallback overhead.
    """
    orig_device = X.device
    work = X.cpu() if orig_device.type == "npu" else X
    try:
        inv = torch.cholesky_inverse(torch.linalg.cholesky(work))
    except Exception:
        inv = torch.linalg.pinv(work, hermitian=True)
    return inv.to(orig_device) if inv.device != orig_device else inv

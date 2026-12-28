"""Stitch a searched DarwinLM configuration onto the teacher model, optionally shrink MLP dimensions,
verify perplexity, and export a standard HuggingFace checkpoint."""
import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data_utils import get_data
from src.device_utils import get_device, resolve_attn_implementation
from src.metrics import compute_perplexity
from struct_prune import load_compressed_weights


def prune_linear_layer(layer: nn.Linear, index: torch.LongTensor, dim: int = 0) -> nn.Linear:
    """Version-independent PyTorch replacement for transformers' removed prune_linear_layer."""
    index = index.to(layer.weight.device)
    W = layer.weight.index_select(dim, index).clone().detach()
    b = None
    if layer.bias is not None:
        b = layer.bias.clone().detach() if dim == 1 else layer.bias[index].clone().detach()
    new_size = list(layer.weight.size())
    new_size[dim] = len(index)
    new_layer = nn.Linear(new_size[1], new_size[0], bias=layer.bias is not None).to(
        device=layer.weight.device, dtype=layer.weight.dtype
    )
    new_layer.weight.requires_grad = False
    new_layer.weight.copy_(W.contiguous())
    new_layer.weight.requires_grad = True
    if layer.bias is not None:
        new_layer.bias.requires_grad = False
        new_layer.bias.copy_(b.contiguous())
        new_layer.bias.requires_grad = True
    return new_layer


def count_parameters(model: torch.nn.Module):
    total = sum(p.numel() for p in model.parameters())
    nonzero = sum(int((p != 0).sum().item()) for p in model.parameters())
    return total, nonzero


def shrink_mlp_channels(model: AutoModelForCausalLM) -> int:
    """Physically remove all-zero MLP intermediate columns (supported by official transformers)."""
    shrunk_layers = 0
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        return 0
    for layer in layers:
        if not hasattr(layer, "mlp") or not hasattr(layer.mlp, "down_proj"):
            continue
        weight = layer.mlp.down_proj.weight.data
        zero_col_mask = torch.all(weight == 0, dim=0)
        if torch.any(zero_col_mask) and not torch.all(zero_col_mask):
            keep_idx = torch.nonzero(~zero_col_mask).flatten().to(weight.device)
            layer.mlp.gate_proj = prune_linear_layer(layer.mlp.gate_proj, keep_idx, dim=0)
            layer.mlp.up_proj = prune_linear_layer(layer.mlp.up_proj, keep_idx, dim=0)
            layer.mlp.down_proj = prune_linear_layer(layer.mlp.down_proj, keep_idx, dim=1)
            shrunk_layers += 1
    return shrunk_layers


def parse_args():
    parser = argparse.ArgumentParser(description="Stitch and export DarwinLM searched architecture.")
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--sparse_weights_path", type=str, required=True)
    parser.add_argument("--sparse_config_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["auto", "float16", "float32", "bfloat16"])
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--attn_implementation", type=str, default=None)
    parser.add_argument("--shrink_mlp", action="store_true", help="Physically shrink pruned MLP dimensions.")
    parser.add_argument("--eval_dataset", type=str, default=None, help="Optional eval dataset (e.g. wikitext2).")
    parser.add_argument("--eval_tokens", type=int, default=16384)
    parser.add_argument("--eval_sequence_length", type=int, default=512)
    return parser.parse_args()


def main():
    args = parse_args()
    device = get_device(0, args.device)
    dtype = getattr(torch, args.dtype) if args.dtype != "auto" else "auto"
    attn_impl = resolve_attn_implementation(args.attn_implementation)

    print(f"[export] Loading base model from {args.model_name_or_path} onto {device}...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation=attn_impl,
    ).to(device)
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=False)

    orig_total, orig_nonzero = count_parameters(model)

    eval_data = None
    teacher_ppl = None
    if args.eval_dataset:
        seq_len = min(args.eval_sequence_length, getattr(model.config, "max_position_embeddings", 2048))
        eval_data = get_data(args.eval_dataset, args.eval_tokens, seq_len, tokenizer, train=False)
        model.eval()
        teacher_ppl = compute_perplexity(model, eval_data)
        print(f"[export] Base teacher PPL ({args.eval_dataset}): {teacher_ppl:.4f}")

    print(f"[export] Applying searched sparse config from {args.sparse_config_path}...")
    model = load_compressed_weights(model, args.sparse_weights_path, args.sparse_config_path)
    _, pruned_nonzero = count_parameters(model)

    shrunk_mlp_layers = 0
    if args.shrink_mlp:
        shrunk_mlp_layers = shrink_mlp_channels(model)
    final_total, final_nonzero = count_parameters(model)

    pruned_ppl = None
    if eval_data is not None:
        model.eval()
        pruned_ppl = compute_perplexity(model, eval_data)
        print(f"[export] Searched student PPL ({args.eval_dataset}): {pruned_ppl:.4f}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Note: homogeneous config HF save works directly when shrink_mlp=False;
    # when per-layer MLP sizes differ, we save both config/tokenizer and full state_dict + layer widths metadata.
    tokenizer.save_pretrained(str(out_dir))
    if not args.shrink_mlp:
        model.save_pretrained(str(out_dir))
    else:
        model.config.save_pretrained(str(out_dir))
        torch.save(model.state_dict(), str(out_dir / "pytorch_model_heterogeneous.bin"))

    summary = {
        "base_model": args.model_name_or_path,
        "sparse_config_path": args.sparse_config_path,
        "device": device,
        "orig_total_params": orig_total,
        "orig_nonzero_params": orig_nonzero,
        "pruned_nonzero_params": pruned_nonzero,
        "effective_sparsity_ratio": round(1.0 - (pruned_nonzero / max(1, orig_total)), 6),
        "shrink_mlp": args.shrink_mlp,
        "shrunk_mlp_layers": shrunk_mlp_layers,
        "exported_tensor_params": final_total,
        "eval_dataset": args.eval_dataset,
        "teacher_ppl": teacher_ppl,
        "student_ppl": pruned_ppl,
    }
    summary_path = out_dir / "export_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[export] Done! Summary written to {summary_path}:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

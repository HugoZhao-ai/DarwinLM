import argparse
import json
import random
import copy
import os
import math
from tqdm import trange
import time
from typing import List, Tuple, Sequence, Optional, Union

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

try:
    import wandb

    has_wandb = True
except ModuleNotFoundError:
    has_wandb = False

from src.data_utils import get_data
from src.common_utils import fix_seed
from src.device_utils import empty_cache, get_device, resolve_attn_implementation, set_device
from src.metrics import compute_perplexity, compute_kl_div, compute_sparse_kl_div
from src.model_utils import layer_order_fn, group_layers

def load_layers(
    model: AutoModelForCausalLM,
    grouped_layer_names: Tuple[Sequence[str]],
    new_state: Tuple[Sequence[int]],
    sparse_weights_path: str,
):
    assert hasattr(model, "state")
    num_groups = len(grouped_layer_names)
    for i in range(num_groups):
        for layer_name, new_level, old_level in zip(grouped_layer_names[i], new_state[i], model.state[i]):
            if new_level != old_level:
                layer = model.get_submodule(layer_name)
                layer.weight.data = torch.load(
                    os.path.join(sparse_weights_path, layer_name, f"{new_level}.pth"), map_location=layer.weight.device
                ).to(layer.weight.dtype)
    # Update model state
    model.state = copy.deepcopy(new_state)


def _adamw_buckets(parameters, lr, max_bytes=256 * 1024**2):
    """Group whole parameters, keeping a large embedding in its own bucket."""
    bucket, size = [], 0
    for param in parameters:
        if not param.requires_grad:
            continue
        nbytes = param.numel() * param.element_size()
        if bucket and size + nbytes > max_bytes:
            yield torch.optim.AdamW(bucket, lr=lr, foreach=False)
            bucket, size = [], 0
        bucket.append(param)
        size += nbytes
    if bucket:
        yield torch.optim.AdamW(bucket, lr=lr, foreach=False)


def _move_moments(optimizer, *, to_cpu):
    # Non-capturable AdamW keeps its scalar step on CPU. Only move the moments.
    for param, state in optimizer.state.items():
        for key in ("exp_avg", "exp_avg_sq"):
            state[key] = state[key].to("cpu" if to_cpu else param.device)


def _step_buckets(optimizers, *, final):
    # AdamW updates parameters independently. All grads are from one backward.
    for optimizer in optimizers:
        _move_moments(optimizer, to_cpu=False)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if final:
            optimizer.state.clear()
        else:
            _move_moments(optimizer, to_cpu=True)


def compute_fitness(model, data, fitness_fn, 
                    target_logits: Optional[torch.Tensor] = None,
                    finetune_data_list: Optional[torch.Tensor] = None,
                    batch_size: int = 1,
                    finetune_lr: float = 1e-5,
                    low_mem_eval: bool = False) -> float:
    if finetune_data_list is not None and len(finetune_data_list) > 0:
        # Fine-tune the model on the provided small subset
        model.train()
        model_device = next(model.parameters()).device
        if low_mem_eval:
            optimizers = list(_adamw_buckets(model.parameters(), finetune_lr))
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=finetune_lr, foreach=False)
        num_samples = len(finetune_data_list)
        for i in trange(0, num_samples, batch_size, desc="Finetune the Candidate", leave=False):
            j = min(i + batch_size, num_samples)
            finetune_data = torch.cat(finetune_data_list[i:j])
            model.zero_grad(set_to_none=True)
            finetune_data = finetune_data.to(model_device)
            outputs = model(finetune_data, labels=finetune_data)
            loss = outputs.loss
            loss.backward()
            del outputs, loss, finetune_data
            if low_mem_eval:
                _step_buckets(optimizers, final=(j == num_samples))
            else:
                optimizer.step()
        if not low_mem_eval:
            optimizer.zero_grad(set_to_none=True)
            del optimizer

    model.eval()
    
    if fitness_fn == "ppl":
        return compute_perplexity(model, data)
    elif fitness_fn == "kl":
        return compute_kl_div(model, data, target_logits)
    elif fitness_fn == "sparse_kl":
        return compute_sparse_kl_div(model, data, target_logits)


def check_token_pools(calibration_data, training_data, eval_budgets, train_budgets):
    # The loader may round budgets down to whole sequences.
    for name, pool, budgets in (("calibration", calibration_data, eval_budgets),
                                ("training", training_data, train_budgets)):
        available = sum(sample.shape[1] for sample in pool)
        for stage, requested in enumerate(budgets, 1):
            if requested > available:
                raise ValueError(
                    f"Selection stage {stage} needs {requested} {name} tokens, but only "
                    f"{available} are available without replacement. Increase --{name}_tokens "
                    "or reduce the corresponding per-selection budget."
                )


def selection(
    model,
    grouped_layer_names,
    sparse_weights_path: str,
    candidates,
    num_survive: int,
    calibration_data,
    num_tokens: int,
    fitness_fn: str = "ppl",
    target_logits: Optional[Union[List[torch.Tensor], Tuple[torch.Tensor]]] = None,
    finetune_data_list: Optional[torch.Tensor] = None,
    low_mem_eval: bool = False,
):
    calibration_minibatch = []
    minibatch_ids = []
    target_logits_minibatch = []
    tokens_used = 0
    while tokens_used < num_tokens:  # generate minibatch with exactly num_tokens tokens
        minibatch_id = random.randint(0, len(calibration_data) - 1)
        if minibatch_id in minibatch_ids:  # avoid duplicates
            continue
        minibatch_ids.append(minibatch_id)
        if tokens_used + calibration_data[minibatch_id].shape[1] > num_tokens:
            calibration_minibatch.append(calibration_data[minibatch_id][:, : num_tokens - tokens_used])
            if fitness_fn == "kl":
                target_logits_minibatch.append(target_logits[minibatch_id][:, : num_tokens - tokens_used])
            elif fitness_fn == "sparse_kl":
                target_logits_minibatch.append(
                    (
                        target_logits[minibatch_id][0][:, : num_tokens - tokens_used],  # TopK indices
                        target_logits[minibatch_id][1][:, : num_tokens - tokens_used],  # TopK values
                    )
                )
            tokens_used = num_tokens
        else:
            calibration_minibatch.append(calibration_data[minibatch_id])
            if fitness_fn in ["kl", "sparse_kl"]:
                target_logits_minibatch.append(target_logits[minibatch_id])
            tokens_used += calibration_data[minibatch_id].shape[1]

    if len(target_logits_minibatch) == 0:
        target_logits_minibatch = None

    fitnesses = []
    fitnesses_before = []
    has_finetune = finetune_data_list is not None and len(finetune_data_list) > 0

    if not has_finetune:
        # Zero-finetune stage: swap weights directly on `model` without duplicating model in HBM/VRAM
        for candidate in candidates:
            load_layers(model, grouped_layer_names, candidate, sparse_weights_path)
            fitness = compute_fitness(
                model,
                calibration_minibatch,
                fitness_fn,
                target_logits_minibatch,
                finetune_data_list=None,
            )
            fitnesses.append(fitness)
        empty_cache()
    elif low_mem_eval:
        # Low-memory training-aware evaluation: snapshot non-database weights on CPU RAM instead of NPU/GPU deepcopy
        pruned_weight_names = {f"{ln}.weight" for grp in grouped_layer_names for ln in grp}
        cpu_backup = {
            name: param.detach().cpu().clone()
            for name, param in model.named_parameters()
            if name not in pruned_weight_names
        }
        for index, candidate in enumerate(candidates, 1):
            print(f"[AdamW] candidate {index}/{len(candidates)} (bucketed)", flush=True)
            # Force full reload of database layers since previous candidate finetuned them in-place
            model.state = [[None] * len(grp) for grp in grouped_layer_names]
            load_layers(model, grouped_layer_names, candidate, sparse_weights_path)
            fitness = compute_fitness(
                model,
                calibration_minibatch,
                fitness_fn,
                target_logits_minibatch,
                finetune_data_list=finetune_data_list,
                low_mem_eval=True,
            )
            print("after fintune fitness is: ", fitness)
            fitnesses.append(fitness)
            for name, param in model.named_parameters():
                if param.grad is not None:
                    param.grad = None
                if name in cpu_backup:
                    param.data.copy_(cpu_backup[name].to(param.device, dtype=param.dtype))
            empty_cache()
        model.state = [[None] * len(grp) for grp in grouped_layer_names]
        del cpu_backup
    else:
        for candidate in candidates:
            model_copy = copy.deepcopy(model)
            load_layers(model_copy, grouped_layer_names, candidate, sparse_weights_path)
            fitness = compute_fitness(
                model_copy,
                calibration_minibatch,
                fitness_fn,
                target_logits_minibatch,
                finetune_data_list=finetune_data_list,
            )
            print("after fintune fitness is: ", fitness)
            fitnesses.append(fitness)
            for param in model_copy.parameters():
                if param.grad is not None:
                    param.grad = None
            del model_copy
            empty_cache()

    # Keep only best
    best_ids = np.argsort(fitnesses)[:num_survive]
    best_fitness_before = None

    if len(fitnesses_before) > 0:
        best_fitness_before = [fitnesses_before[i] for i in best_ids]
    return [candidates[i] for i in best_ids], [fitnesses[i] for i in best_ids], best_fitness_before


def parse_args():
    parser = argparse.ArgumentParser()
    # Model params
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        required=True,
        help="The name or path to the model being pruned",
    )
    parser.add_argument(
        "--sparse_finetuned_weight_path",
        type=str,
        help="The path to the sparse model after finetuning",
    )
    parser.add_argument(
        "--sparse_config_path",
        type=str,
        help="The  path to the sparse model config",
    )
    parser.add_argument(
        "--gradual_database",
        type=str,
        help="The  path to the sparse model config",
    )
    parser.add_argument(
        "--tokenizer_name",
        type=str,
        default=None,
        help="The name or path to the tokenizer. By default use model tokenizer.",
    )
    # Data params
    parser.add_argument(
        "--calibration_data",
        type=str,
        required=True,
        help="The name or dataset or path used for calibration.",
    )
    parser.add_argument("--calibration_tokens", default=524288, type=int, help="Number of tokens for calibration.")
    parser.add_argument("--training_tokens", default=524288, type=int, help="Number of tokens for calibration.")
    parser.add_argument(
        "--calibration_sequence_length", default=None, type=int, help="Length of calibration sequences."
    )
    parser.add_argument(
        "--eval_datasets",
        nargs="+",
        type=str,
        default=["fineweb_edu", "wikitext2", "c4"],
        help="Datasets used for evaluation",
    )
    parser.add_argument("--eval_every", default=1, type=int, help="Eval every # generations.")
    parser.add_argument("--eval_tokens", default=524288, type=int, help="Number of tokens for evaluation.")
    parser.add_argument("--eval_sequence_length", default=None, type=int, help="Length of evaluation sequences.")
    parser.add_argument("--fitness_fn", choices=["ppl", "kl", "sparse_kl"], default="kl", help="Fitness function.")
    # Logging params
    parser.add_argument("--log_wandb", default=False, action="store_true", help="Whether to log to W&B")
    parser.add_argument(
        "--save_freq",
        type=int,
        default=100,
        help="steps to save",
    )
    # Evolutionary Search params
    parser.add_argument("--generations", type=int, required=True, help="Number of generations in evolutionary search")
    parser.add_argument("--offspring", type=int, required=True, help="Number of offspring generated in each generation")
    parser.add_argument(
        "--target_level",
        type=float,
        required=True,
        help="Base level for all layers. If no integer, initialize random with this average",
    )
    parser.add_argument(
        "--gradual_target_level",
        type=float,
        help="Base level for all layers. If no integer, initialize random with this average",
    )
    parser.add_argument("--sparse_weights_path", type=str, required=True, help="Path to quantized weights")
    parser.add_argument(
        "--survivors_per_selection",
        type=int,
        nargs="+",
        required=True,
        help="Number of survivors after each stage of selection",
    )
    parser.add_argument(
        "--tokens_per_selection",
        type=int,
        nargs="+",
        required=True,
        help="Number of calibration tokens at each stage of selection",
    )
    parser.add_argument(
        "--training_tokens_per_selection",
        type=int,
        nargs="+",
        required=True,
        help="Number of calibration tokens at each stage of selection",
    )
    parser.add_argument(
        "--initially_generated",
        type=int,
        help="Only for non-integer initial level: Number of search points generated in the beginning; fittest are selected for the initial population",
    )
    parser.add_argument(
        "--initial_tokens",
        type=int,
        help="Only for non-integer initial level: Number of calibration tokens used for the initial generation",
    )
    parser.add_argument(
        "--kl_topk",
        type=int,
        default=10,
        help="TopK logits in KL-divergence (for sparse_kl fitness function)",
    )
    # TODO infer automatically from configuration
    parser.add_argument(
        "--step_size",
        type=int,
        default=1,
        help="Step size between adjacent levels",
    )
    # Misc params
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "float16", "float32", "bfloat16"],
        help="dtype to load the model.",
    )
    parser.add_argument("--seed", default=0, type=int, help="Random seed.")
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default=None,
        choices=["eager", "sdpa", "flash_attention_2"],
        help="Attention implementation: eager, sdpa, or flash_attention_2",
    )
    parser.add_argument("--use_fast_tokenizer", action="store_true", help="Whether to use fast tokenizer.")
    parser.add_argument("--device", type=str, default="auto", help="Target device (auto, npu:0, cuda:0, cpu).")
    parser.add_argument(
        "--device_map",
        type=str,
        default=None,
        help="Optional HuggingFace device_map (e.g. 'auto' for multi-GPU/NPU model sharding).",
    )
    parser.add_argument(
        "--low_mem_eval",
        action="store_true",
        help="Evaluate candidates in-place using CPU parameter backup instead of duplicating model on NPU/GPU.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./",
        help="Directory to write searched architecture configs and summary.",
    )
    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    # Sanity checks
    if not (len(args.survivors_per_selection) == len(args.tokens_per_selection)
            == len(args.training_tokens_per_selection)):
        raise ValueError("All three selection lists must have the same length")
    if min(args.tokens_per_selection) <= 0 or min(args.training_tokens_per_selection) < 0:
        raise ValueError("Calibration budgets must be positive and training budgets nonnegative")
    assert args.survivors_per_selection[-1] == 1, "Last stage should have only one survivor"
    if int(args.target_level) != args.target_level:
        assert args.initially_generated is not None, "Need initially_generated for non-integer initial level"
        assert args.initial_tokens is not None, "Need initial_tokens for non-integer initial level"
    # Fix seed
    fix_seed(args.seed)
    # Init W&B logger
    if args.log_wandb:
        assert has_wandb, "`wandb` not installed, try pip install `wandb`"
        wandb.init(config=args)
    # init device
    device = get_device(0, args.device)
    set_device(device)
    print(f"[evo_search] using device={device}, device_map={args.device_map}, low_mem_eval={args.low_mem_eval}")
    args.attn_implementation = resolve_attn_implementation(args.attn_implementation)
    if args.dtype != "auto":
        args.dtype = getattr(torch, args.dtype)
    # Load model
    load_kwargs = dict(
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        torch_dtype=args.dtype,
        attn_implementation=args.attn_implementation,
    )
    if args.device_map:
        load_kwargs["device_map"] = args.device_map
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, **load_kwargs)
    if not args.device_map:
        model = model.to(device)
    model.config.use_cache = False  # do not use cache
    # Tokenizer (try requested mode first, fallback automatically)
    tok_path = args.tokenizer_name or args.model_name_or_path
    try:
        tokenizer = AutoTokenizer.from_pretrained(tok_path, use_fast=args.use_fast_tokenizer, trust_remote_code=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(
            tok_path, use_fast=not args.use_fast_tokenizer, trust_remote_code=True
        )
    # Load calibration data
    args.calibration_sequence_length = args.calibration_sequence_length or min(
        model.config.max_position_embeddings, 8192
    )
    calibration_data = get_data(
        args.calibration_data, args.calibration_tokens, args.calibration_sequence_length, tokenizer, train=True
    )
    training_data = get_data(
        args.calibration_data,
        args.training_tokens, args.calibration_sequence_length, tokenizer, train=True, seed=123
    )
    check_token_pools(calibration_data, training_data, args.tokens_per_selection,
                      args.training_tokens_per_selection)
    # Load eval datasets
    args.eval_sequence_length = args.eval_sequence_length or min(model.config.max_position_embeddings, 8192)
    eval_datasets = []
    for eval_dataset_name in args.eval_datasets:
        eval_datasets.append(
            get_data(
                eval_dataset_name,
                args.eval_tokens,  # ignored for WikiText2 and C4
                args.eval_sequence_length,
                tokenizer,
                train=False,
            )
        )
    target_logits = []
    if args.fitness_fn == "kl":
        # Compute target logits (calibration)
        for i in trange(0, len(calibration_data), desc="Computing target logits (calib)", leave=False):
            with torch.no_grad():
                target_logits.append(model(calibration_data[i].to(device)).logits.cpu())

    elif args.fitness_fn == "sparse_kl":
        # Compute target logits (calibration)
        for i in trange(0, len(calibration_data), desc="Computing target logits (calib)", leave=False):
            with torch.no_grad():
                logits = model(calibration_data[i].to(device)).logits.cpu()
                topk_values, topk_indices = logits.topk(k=args.kl_topk, dim=-1)
                target_logits.append((topk_values, topk_indices))

    # Prepare layers and initial state
    layer_names = []
    for layer_name in os.listdir(args.sparse_weights_path):
        if os.path.isdir(os.path.join(args.sparse_weights_path, layer_name)):
            layer_names.append(layer_name)
    # Sort layers
    layer_names = sorted(layer_names, key=layer_order_fn)
    # Group layers
    grouped_layer_names = group_layers(model, layer_names, "name") # Only allow mutations between same type of layers
    print(grouped_layer_names)
    num_groups = len(grouped_layer_names)
    # Loaded state
    model.state = [[None] * len(names) for names in grouped_layer_names]

    target_bits = 0
    quantizable_weights = 0
    for group_id in range(len(grouped_layer_names)):
        for i, layer_name in enumerate(grouped_layer_names[group_id]):
            target_bits += int(model.get_submodule(layer_name).weight.numel() * args.target_level)
            quantizable_weights += model.get_submodule(layer_name).weight.numel()

    # Initialization
    parent = None
    parent = [[int(args.target_level) for _ in names] for names in grouped_layer_names]
    train_fitness = float("inf")
    
    log_dict = {}
    for generation in range(args.generations):
        load_layers(model, grouped_layer_names, parent, args.sparse_weights_path)

        print(f"Generation {generation + 1}/{args.generations}")
        print(f"Current search point:")
        for group in parent:
            print(group)
        print(f"Train fitness: {train_fitness:.4e}")

        
        # Evaluate current search point
        if generation % args.eval_every == 0:
            for eval_dataset_name, eval_dataset in zip(args.eval_datasets, eval_datasets):
                ppl_eval = compute_perplexity(model, eval_dataset)
                print(f"{eval_dataset_name}: {ppl_eval:.2f}")
                log_dict[f"ppl_eval/{eval_dataset_name}"] = ppl_eval
            ppl_train = compute_perplexity(model, calibration_data)
            print(f"ppl_train: {ppl_train:.2f}")
            log_dict["ppl_train"] = ppl_train
        if args.log_wandb:
            wandb.log(log_dict)

        offspring_list = []

        while len(offspring_list) < args.offspring:
            offspring = copy.deepcopy(parent)
            # mutate offspring
            num_flips = min(random.randint(1, 3), random.randint(1, 3))  # bias towards lower values


            for _ in range(num_flips):
                # Select random group, proportional to the number of layers in a group
                group_id = random.choices(
                    range(len(grouped_layer_names)), weights=[len(g) for g in grouped_layer_names]
                )[0]
                group = grouped_layer_names[group_id]

                # Positions where compression can be decreased
                decr_ids = []
                for i, layer_name in enumerate(group):
                    level = offspring[group_id][i]
                    if os.path.exists(
                        os.path.join(args.sparse_weights_path, layer_name, f"{level - args.step_size}.pth")
                    ):
                        decr_ids.append(i)
                assert len(decr_ids) > 0, "There is no way to decrease compression level."
                decr_id = random.choice(decr_ids)
                # Positions where compression can be increased
                incr_ids = []
                for i, layer_name in enumerate(group):
                    level = offspring[group_id][i]
                    if os.path.exists(
                        os.path.join(args.sparse_weights_path, layer_name, f"{level + args.step_size}.pth")
                    ):
                        incr_ids.append(i)
                assert len(incr_ids) > 0, "There is no way to increase compression level."
                incr_id = random.choice(incr_ids)

                offspring[group_id][decr_id] -= args.step_size
                offspring[group_id][incr_id] += args.step_size

            if offspring in offspring_list or offspring in [parent]:  # Avoid duplicates
                continue
            offspring_list.append(offspring)

        for i, (num_survive, num_tokens, num_train_tokens) in enumerate(zip(args.survivors_per_selection, args.tokens_per_selection, args.training_tokens_per_selection)):
            if num_survive == args.survivors_per_selection[-1]:
                if parent not in offspring_list:  # Elitist EA
                    offspring_list.append(parent)

            print(f"[selection {i+1}/{len(args.tokens_per_selection)}] candidates={len(offspring_list)} "
                  f"keep={num_survive} calibration={num_tokens} training={num_train_tokens}", flush=True)
            training_token_used = 0
            minibatch_ids = []
            training_minibatch = []
            while training_token_used < num_train_tokens:
                minibatch_id = random.randint(0, len(training_data) - 1)
                if minibatch_id in minibatch_ids:  # avoid duplicates
                    continue
                minibatch_ids.append(minibatch_id)
                training_minibatch.append(training_data[minibatch_id])
                training_token_used += training_data[minibatch_id].shape[1]

            offspring_list, train_fitnesses, train_fitnesses_before_finetune = selection(
                model=model,
                grouped_layer_names=grouped_layer_names,
                sparse_weights_path=args.sparse_weights_path,
                candidates=offspring_list,
                num_survive=num_survive,
                calibration_data=calibration_data,
                num_tokens=num_tokens,
                fitness_fn=args.fitness_fn,
                target_logits=target_logits,
                finetune_data_list=training_minibatch,
                low_mem_eval=args.low_mem_eval,
            )
        # In the end we have lists with a single element (only 1 survivor in last selection step)
        train_fitness = train_fitnesses[0]
        parent = offspring_list[0]
        print(f"Train fitnesses: {train_fitness:.2e}")
        log_dict["train_fitness"] = train_fitness
        if train_fitnesses_before_finetune is not None:
            train_fitness_before_finetune = train_fitnesses_before_finetune[0]
            print(f"Train fitnesses before finetune: {train_fitness_before_finetune:.2e}")
            log_dict["train_fitness_before_finetune"] = train_fitness_before_finetune
        # Save configuration
        if (generation + 1) % args.save_freq == 0:
            model_name = args.model_name_or_path.rstrip("/").split("/")[-1]
            configuration_name = f"evo-{args.fitness_fn}-configuration-{args.target_level}-{model_name}-{generation}step.txt"
            with open(os.path.join(args.output_dir, configuration_name), "w") as f:
                for i in range(num_groups):
                    f.write(
                        "\n".join([f"{layer_name}: {level}" for layer_name, level in zip(grouped_layer_names[i], parent[i])])
                    )
                    if i != num_groups - 1:
                        f.write("\n")
    # Ensure model has the final winning configuration loaded before final evaluation
    load_layers(model, grouped_layer_names, parent, args.sparse_weights_path)
    # Always write best_config.txt to output_dir
    best_cfg_path = os.path.join(args.output_dir, "best_config.txt")
    with open(best_cfg_path, "w") as f:
        for i in range(num_groups):
            f.write("\n".join([f"{layer_name}: {level}" for layer_name, level in zip(grouped_layer_names[i], parent[i])]))
            if i != num_groups - 1:
                f.write("\n")
    # Log final configuration
    print(f"Final configuration saved to {best_cfg_path}:")
    for group in parent:
        print(group)
    # Final evaluation
    final_eval_metrics = {}
    for eval_dataset_name, eval_dataset in zip(args.eval_datasets, eval_datasets):
        ppl_eval = compute_perplexity(model, eval_dataset)
        print(f"{eval_dataset_name}: {ppl_eval:.2f}")
        log_dict[f"ppl_eval/{eval_dataset_name}"] = ppl_eval
        final_eval_metrics[eval_dataset_name] = ppl_eval
    ppl_train = compute_perplexity(model, calibration_data)
    print(f"ppl_train: {ppl_train:.2f}")
    log_dict["ppl_train"] = ppl_train
    summary_path = os.path.join(args.output_dir, "search_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": args.model_name_or_path,
                "device": device,
                "generations": args.generations,
                "offspring": args.offspring,
                "target_level": args.target_level,
                "fitness_fn": args.fitness_fn,
                "final_train_fitness": float(train_fitness),
                "ppl_train": float(ppl_train),
                "ppl_eval": final_eval_metrics,
                "best_config_path": best_cfg_path,
                "final_levels": {
                    grouped_layer_names[i][j]: int(parent[i][j])
                    for i in range(num_groups)
                    for j in range(len(grouped_layer_names[i]))
                },
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    if args.log_wandb:
        wandb.log(log_dict)


if __name__ == "__main__":
    time_start = time.time()
    main()
    time_end = time.time()
    print('time cost: ', time_end - time_start,'s')

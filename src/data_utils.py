import json
import os
import random
from pathlib import Path
from typing import Iterable, List

import torch
from tqdm import trange
from transformers import AutoTokenizer

from src.dist_utils import is_main, print_on_main


def _require_hf_datasets():
    try:
        from datasets import load_dataset, load_from_disk
        return load_dataset, load_from_disk
    except ImportError as exc:
        raise ImportError(
            "HuggingFace `datasets` is required when local ./data/*.jsonl files are not pre-downloaded. "
            "Run `bash scripts/setup_env.sh` or `pip install datasets`."
        ) from exc


def _default_data_dir() -> Path:
    env_dir = os.environ.get("DARWINLM_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parents[1] / "data"


def _read_jsonl_texts(path: Path) -> List[str]:
    texts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            txt = obj.get("text", "")
            if txt:
                texts.append(txt)
    return texts


def _pack_texts_to_tensors(
    texts: Iterable[str],
    tokenizer: AutoTokenizer,
    num_tokens: int,
    sequence_length: int,
    train: bool = True,
    seed: int = 0,
) -> List[torch.Tensor]:
    text_list = list(texts)
    if not text_list:
        raise ValueError("Empty text corpus provided for dataset loading.")

    if not train:
        joined = "\n\n".join(text_list)
        all_tokens = tokenizer(joined, return_tensors="pt", add_special_tokens=False).input_ids
        if num_tokens and num_tokens > 0:
            max_tokens = min(all_tokens.numel(), max(num_tokens, sequence_length))
            all_tokens = all_tokens[:, :max_tokens]
        num_samples = max(1, all_tokens.numel() // sequence_length)
        if all_tokens.shape[1] < sequence_length:
            # Repeat if tiny synthetic corpus is shorter than sequence_length
            reps = (sequence_length // max(1, all_tokens.shape[1])) + 2
            all_tokens = all_tokens.repeat(1, reps)
            num_samples = 1
        return [all_tokens[:, i * sequence_length : (i + 1) * sequence_length] for i in range(num_samples)]

    rng = random.Random(seed)
    indices = list(range(len(text_list)))
    rng.shuffle(indices)

    data: List[torch.Tensor] = []
    tokens_collected = 0
    buffer = torch.tensor([[]], dtype=torch.int64)
    sep = tokenizer("\n\n", return_tensors="pt", add_special_tokens=False).input_ids

    idx_pos = 0
    while tokens_collected < num_tokens:
        txt = text_list[indices[idx_pos % len(indices)]]
        idx_pos += 1
        toks = tokenizer(txt, return_tensors="pt", add_special_tokens=False).input_ids
        if toks.numel() == 0:
            continue
        buffer = torch.cat([buffer, toks, sep], dim=1) if buffer.numel() > 0 else torch.cat([toks, sep], dim=1)
        while buffer.shape[1] >= sequence_length and tokens_collected < num_tokens:
            chunk = buffer[:, :sequence_length]
            buffer = buffer[:, sequence_length:]
            data.append(chunk)
            tokens_collected += sequence_length

    return data


def collect_samples_with_join(
    data_iter: Iterable, tokenizer: AutoTokenizer, num_samples: int, sequence_length: int, text_key: str = "text"
):
    data = []
    pbar = trange(num_samples, total=num_samples, desc="Preparing calibration data", disable=not is_main())
    samples_collected = 0
    current_sample = torch.tensor([], dtype=torch.int64)
    sep = tokenizer("\n\n", return_tensors="pt", add_special_tokens=False).input_ids
    for sample in data_iter:
        tokenized_sample = tokenizer(sample[text_key], return_tensors="pt", add_special_tokens=False).input_ids
        if current_sample.numel() == 0:
            current_sample = tokenized_sample
        else:
            current_sample = torch.cat([current_sample, tokenized_sample], dim=1)
        if current_sample.numel() >= sequence_length:
            samples_collected += 1
            pbar.update()
            data.append(current_sample[:, :sequence_length])
            current_sample = torch.tensor([], dtype=torch.int64)
        else:
            current_sample = torch.cat([current_sample, sep], dim=1)
        if samples_collected >= num_samples:
            break
    return data


def get_wikitext2(
    num_samples: int,
    sequence_length: int,
    tokenizer: AutoTokenizer,
    train: bool = True,
):
    num_samples = max(1, num_samples)
    data_dir = _default_data_dir()
    local_jsonl = data_dir / ("wikitext2_train.jsonl" if train else "wikitext2_test.jsonl")
    local_hf_dir = data_dir / "wikitext2"

    if local_jsonl.is_file():
        print_on_main(f"Loading WikiText2 from local JSONL: {local_jsonl}")
        texts = _read_jsonl_texts(local_jsonl)
        joined = "\n\n".join(texts)
        tokens = tokenizer(joined, return_tensors="pt", add_special_tokens=False).input_ids
        if tokens.shape[1] <= sequence_length + 1:
            reps = ((sequence_length + 2) // max(1, tokens.shape[1])) + 2
            tokens = tokens.repeat(1, reps)
        if train:
            data = []
            for _ in trange(num_samples, total=num_samples, desc="Preparing calibration data", disable=not is_main()):
                i = random.randint(0, tokens.shape[1] - sequence_length - 1)
                data.append(tokens[:, i : i + sequence_length])
            return data
        test_samples = max(1, tokens.numel() // sequence_length)
        return [tokens[:, i * sequence_length : (i + 1) * sequence_length] for i in range(test_samples)]

    print_on_main("Loading WikiText2")
    load_dataset, load_from_disk = _require_hf_datasets()
    if local_hf_dir.is_dir():
        ds_all = load_from_disk(str(local_hf_dir))
        dataset = ds_all["train" if train else "test"]
    else:
        dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train" if train else "test")

    joined = "\n\n".join(dataset["text"])
    tokens = tokenizer(joined, return_tensors="pt", add_special_tokens=False).input_ids
    if train:
        data = []
        for _ in trange(num_samples, total=num_samples, desc="Preparing calibration data", disable=not is_main()):
            i = random.randint(0, tokens.shape[1] - sequence_length - 1)
            data.append(tokens[:, i : i + sequence_length])
        return data
    test_samples = max(1, tokens.numel() // sequence_length)
    return [tokens[:, i * sequence_length : (i + 1) * sequence_length] for i in range(test_samples)]


def get_fineweb_edu(
    num_tokens: int,
    sequence_length: int,
    tokenizer: AutoTokenizer,
    train: bool = True,
    seed: int = 0,
):
    data_dir = _default_data_dir()
    local_jsonl = data_dir / ("fineweb_edu_train.jsonl" if train else "fineweb_edu_eval.jsonl")
    if local_jsonl.is_file():
        print_on_main(f"Loading FineWeb-Edu from local JSONL: {local_jsonl}")
        texts = _read_jsonl_texts(local_jsonl)
        data = _pack_texts_to_tensors(texts, tokenizer, num_tokens, sequence_length, train=train, seed=seed)
        print_on_main(f"Total tokens loaded: {sum(sample.shape[1] for sample in data)}")
        return data

    use_streaming = os.environ.get("DARWINLM_STREAMING", "1") != "0"
    load_dataset, _ = _require_hf_datasets()
    print_on_main(f"Loading FineWeb-Edu (streaming={use_streaming})")
    if use_streaming:
        dataset = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
        if not train:
            dataset = dataset.skip(5000)
        dataset = dataset.shuffle(seed=seed, buffer_size=2000)
        data_iter = iter(dataset)
    else:
        dataset = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train")
        if train:
            dataset = dataset.select(range(dataset.num_rows // 2))
        else:
            dataset = dataset.select(range(dataset.num_rows // 2, dataset.num_rows))
        dataset = dataset.shuffle(seed=seed)
        data_iter = iter(dataset)

    tokens_to_load = num_tokens
    data = []
    while tokens_to_load > 0:
        sample = next(data_iter)
        tokenized_sample = tokenizer(sample["text"], return_tensors="pt", add_special_tokens=False).input_ids
        if tokenized_sample.numel() == 0:
            continue
        tokenized_sample = tokenized_sample[:, : min(tokenized_sample.shape[1], tokens_to_load)]
        while tokenized_sample.shape[1] > sequence_length:
            data.append(tokenized_sample[:, :sequence_length])
            tokenized_sample = tokenized_sample[:, sequence_length:]
            tokens_to_load -= sequence_length
        if tokenized_sample.shape[1] > 0 and tokens_to_load > 0:
            # Keep uniform sequence_length chunks when possible
            if tokenized_sample.shape[1] == sequence_length or len(data) == 0:
                data.append(tokenized_sample)
                tokens_to_load -= tokenized_sample.shape[1]
    print_on_main(f"Total tokens loaded: {sum(sample.shape[1] for sample in data)}")
    return data


def get_c4(
    num_samples: int,
    sequence_length: int,
    tokenizer: AutoTokenizer,
    train: bool = True,
):
    num_samples = max(1, num_samples)
    data_dir = _default_data_dir()
    local_jsonl = data_dir / ("c4_train.jsonl" if train else "c4_val.jsonl")
    if local_jsonl.is_file():
        print_on_main(f"Loading C4 from local JSONL: {local_jsonl}")
        texts = _read_jsonl_texts(local_jsonl)
        return _pack_texts_to_tensors(
            texts, tokenizer, num_samples * sequence_length, sequence_length, train=train, seed=0
        )

    print_on_main("Loading C4")
    load_dataset, _ = _require_hf_datasets()
    if train:
        dataset = load_dataset(
            "allenai/c4",
            "default",
            data_files={"train": "en/c4-train.00000-of-01024.json.gz"},
            split="train",
            revision="607bd4c8450a42878aa9ddc051a65a055450ef87",
        )
        return collect_samples_with_join(iter(dataset), tokenizer, num_samples, sequence_length)

    dataset = load_dataset(
        "allenai/c4",
        "default",
        data_files={"validation": "en/c4-validation.00000-of-00008.json.gz"},
        split="validation[:1100]",
        revision="607bd4c8450a42878aa9ddc051a65a055450ef87",
    )
    test_tokens = tokenizer("\n\n".join(dataset["text"]), return_tensors="pt", add_special_tokens=False).input_ids
    test_samples = max(1, test_tokens.numel() // sequence_length)
    return [test_tokens[:, i * sequence_length : (i + 1) * sequence_length] for i in range(test_samples)]


def get_data(
    data_name_or_path: str,
    num_tokens: int,
    sequence_length: int,
    tokenizer: AutoTokenizer,
    train: bool = True,
    seed: int = 0,
) -> List[torch.Tensor]:
    if os.path.isfile(data_name_or_path):
        if data_name_or_path.endswith(".jsonl"):
            texts = _read_jsonl_texts(Path(data_name_or_path))
            return _pack_texts_to_tensors(texts, tokenizer, num_tokens, sequence_length, train=train, seed=seed)
        data = torch.load(data_name_or_path)[: max(1, num_tokens // sequence_length)]
        return [sample[:, :sequence_length] for sample in data]
    if data_name_or_path == "wikitext2":
        return get_wikitext2(max(1, num_tokens // sequence_length), sequence_length, tokenizer, train)
    if data_name_or_path == "c4":
        return get_c4(max(1, num_tokens // sequence_length), sequence_length, tokenizer, train)
    if data_name_or_path == "fineweb_edu":
        return get_fineweb_edu(num_tokens, sequence_length, tokenizer, train=train, seed=seed)
    print(data_name_or_path)
    raise ValueError(f"Unknown dataset: {data_name_or_path}")

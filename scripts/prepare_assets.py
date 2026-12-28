"""One-click data & model downloader / offline smoke-asset builder for DarwinLM.
Works both with HuggingFace `datasets` and with zero-`datasets` direct HTTPS/Mirror downloads."""
import argparse
import gzip
import io
import json
import os
import urllib.request
from pathlib import Path


def auto_configure_hf_endpoint() -> str:
    if os.environ.get("HF_ENDPOINT"):
        ep = os.environ["HF_ENDPOINT"].rstrip("/")
        print(f"[download] Using user-specified HF_ENDPOINT={ep}")
        return ep
    try:
        req = urllib.request.Request("https://huggingface.co", method="HEAD")
        with urllib.request.urlopen(req, timeout=4) as resp:
            if resp.status < 500:
                print("[download] Direct connection to https://huggingface.co is healthy.")
                return "https://huggingface.co"
    except Exception:
        pass
    mirror = "https://hf-mirror.com"
    os.environ["HF_ENDPOINT"] = mirror
    print(f"[download] https://huggingface.co unreachable or slow; auto-switched to HF_ENDPOINT={mirror}")
    return mirror


def write_jsonl(path: Path, texts) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8") as f:
        for t in texts:
            if t and t.strip():
                f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
                count += 1
    return count


def _http_download_bytes(url: str, max_bytes: int = 0) -> bytes:
    headers = {"User-Agent": "DarwinLM-Downloader/1.0"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if max_bytes > 0:
        headers["Range"] = f"bytes=0-{max_bytes - 1}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "DarwinLM-Downloader/1.0"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    return dest


def _read_parquet_texts(parquet_path: Path, max_rows: int = 0):
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path, columns=["text"])
    col = table["text"].to_pylist()
    return col[:max_rows] if max_rows > 0 else col


def make_smoke_assets(data_dir: Path, model_dir: Path) -> None:
    """Create a tiny 4-layer Llama checkpoint + fast tokenizer + synthetic WikiText2 fallback (100% offline)."""
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    model_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = model_dir / "config.json"
    if not cfg_file.exists():
        print(f"[smoke-assets] Creating tiny 4-layer Llama model at {model_dir}...")
        base_words = [
            "<unk>", "<s>", "</s>", "<pad>", "\n", ".", ",", "the", "of", "and", "in", "to", "a", "is",
            "for", "on", "that", "with", "as", "by", "neural", "architecture", "search", "model", "layer",
            "attention", "matrix", "hardware", "ascend", "cube", "vector", "memory", "bandwidth", "pruning",
            "evolution", "mutation", "fitness", "teacher", "student", "distillation", "throughput", "latency",
            "language", "transformer", "token", "sequence", "block", "channel", "head", "expert", "optimize",
        ]
        vocab = {w: i for i, w in enumerate(base_words)}
        for idx in range(len(vocab), 512):
            vocab[f"tok_{idx}"] = idx

        tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
        tok_obj.pre_tokenizer = Whitespace()
        fast_tok = PreTrainedTokenizerFast(
            tokenizer_object=tok_obj,
            unk_token="<unk>",
            bos_token="<s>",
            eos_token="</s>",
            pad_token="<pad>",
        )
        fast_tok.save_pretrained(str(model_dir))

        torch.manual_seed(42)
        config = LlamaConfig(
            vocab_size=len(vocab),
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=512,
            rms_norm_eps=1e-5,
        )
        model = LlamaForCausalLM(config)
        model.save_pretrained(str(model_dir))
        print(f"[smoke-assets] Tiny model saved ({sum(p.numel() for p in model.parameters()):,} params).")
    else:
        print(f"[smoke-assets] Reusing existing tiny model at {model_dir}")

    wt_train = data_dir / "wikitext2_train.jsonl"
    wt_test = data_dir / "wikitext2_test.jsonl"
    if not wt_train.exists() or not wt_test.exists():
        print(f"[smoke-assets] Generating offline fallback text corpus in {data_dir}...")
        paragraph = (
            "neural architecture search optimize transformer language model layer attention and matrix throughput "
            "on ascend hardware cube and vector units with evolutionary pruning mutation fitness and teacher "
            "student distillation for low latency memory bandwidth efficiency . "
        ) * 20
        write_jsonl(wt_train, [paragraph for _ in range(120)])
        write_jsonl(wt_test, [paragraph for _ in range(30)])


def download_datasets(data_dir: Path, fineweb_docs: int = 4000, c4_val_docs: int = 1100) -> None:
    endpoint = auto_configure_hf_endpoint()
    data_dir.mkdir(parents=True, exist_ok=True)
    has_datasets_pkg = False
    try:
        from datasets import load_dataset  # noqa: F401
        has_datasets_pkg = True
    except ImportError:
        pass

    # 1. WikiText-2 (direct single-file Parquet via endpoint is fast & works with or without `datasets`)
    print("[1/3] Downloading WikiText-2 (wikitext-2-raw-v1)...")
    try:
        tr_pq = _download_file(
            f"{endpoint}/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet",
            data_dir / "_tmp_wt2_train.parquet",
        )
        te_pq = _download_file(
            f"{endpoint}/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet",
            data_dir / "_tmp_wt2_test.parquet",
        )
        n_tr = write_jsonl(data_dir / "wikitext2_train.jsonl", _read_parquet_texts(tr_pq))
        n_te = write_jsonl(data_dir / "wikitext2_test.jsonl", _read_parquet_texts(te_pq))
        tr_pq.unlink(missing_ok=True)
        te_pq.unlink(missing_ok=True)
        print(f"  -> Saved WikiText-2: train={n_tr} lines, test={n_te} lines.")
    except Exception as exc:
        if not has_datasets_pkg:
            raise
        from datasets import load_dataset
        print(f"  -> Direct Parquet fallback to `datasets` ({exc})...")
        ds_train = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        ds_test = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        n_tr = write_jsonl(data_dir / "wikitext2_train.jsonl", ds_train["text"])
        n_te = write_jsonl(data_dir / "wikitext2_test.jsonl", ds_test["text"])
        print(f"  -> Saved WikiText-2: train={n_tr} lines, test={n_te} lines.")

    # 2. C4 validation slice (pure standard-library gzip + json streaming, ~15MB max)
    print(f"[2/3] Downloading C4 validation slice ({c4_val_docs} docs)...")
    try:
        c4_url = f"{endpoint}/datasets/allenai/c4/resolve/main/en/c4-validation.00000-of-00008.json.gz"
        headers = {"User-Agent": "DarwinLM-Downloader/1.0"}
        req = urllib.request.Request(c4_url, headers=headers)
        c4_texts = []
        with urllib.request.urlopen(req, timeout=120) as resp:
            with gzip.GzipFile(fileobj=resp) as gz:
                for raw_line in gz:
                    if len(c4_texts) >= c4_val_docs:
                        break
                    obj = json.loads(raw_line.decode("utf-8"))
                    c4_texts.append(obj.get("text", ""))
        n_c4 = write_jsonl(data_dir / "c4_val.jsonl", c4_texts)
        print(f"  -> Saved C4 validation: {n_c4} docs.")
    except Exception as exc:
        print(f"  -> [WARN] C4 download skipped ({exc}).")

    # 3. FineWeb-Edu calibration/recovery subset
    eval_docs = min(1000, max(50, fineweb_docs // 4))
    print(f"[3/3] Downloading FineWeb-Edu subset ({fineweb_docs} train docs + {eval_docs} eval docs)...")
    if has_datasets_pkg:
        from datasets import load_dataset
        fw_stream = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
        train_texts, eval_texts = [], []
        for idx, row in enumerate(fw_stream):
            txt = row.get("text", "")
            if idx < fineweb_docs:
                train_texts.append(txt)
            elif idx < fineweb_docs + eval_docs:
                eval_texts.append(txt)
            else:
                break
        n_fw_tr = write_jsonl(data_dir / "fineweb_edu_train.jsonl", train_texts)
        n_fw_ev = write_jsonl(data_dir / "fineweb_edu_eval.jsonl", eval_texts)
        print(f"  -> Saved FineWeb-Edu via streaming: train={n_fw_tr} docs, eval={n_fw_ev} docs.")
    else:
        # Zero-`datasets` fallback: download C4 train shard 00000 via gzip stream for calibration/recovery
        print("  -> `datasets` package not installed; streaming C4/FineWeb-compatible calibration docs via HTTPS...")
        c4_tr_url = f"{endpoint}/datasets/allenai/c4/resolve/main/en/c4-train.00000-of-01024.json.gz"
        req = urllib.request.Request(c4_tr_url, headers={"User-Agent": "DarwinLM-Downloader/1.0"})
        train_texts, eval_texts = [], []
        with urllib.request.urlopen(req, timeout=120) as resp:
            with gzip.GzipFile(fileobj=resp) as gz:
                for idx, raw_line in enumerate(gz):
                    obj = json.loads(raw_line.decode("utf-8"))
                    txt = obj.get("text", "")
                    if idx < fineweb_docs:
                        train_texts.append(txt)
                    elif idx < fineweb_docs + eval_docs:
                        eval_texts.append(txt)
                    else:
                        break
        n_fw_tr = write_jsonl(data_dir / "fineweb_edu_train.jsonl", train_texts)
        n_fw_ev = write_jsonl(data_dir / "fineweb_edu_eval.jsonl", eval_texts)
        write_jsonl(data_dir / "c4_train.jsonl", train_texts)
        print(f"  -> Saved calibration/recovery corpus: train={n_fw_tr} docs, eval={n_fw_ev} docs.")


def download_hf_model(model_id: str, save_dir: Path) -> None:
    auto_configure_hf_endpoint()
    from huggingface_hub import snapshot_download

    save_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    print(f"[model] Downloading {model_id} -> {save_dir} ...")
    snapshot_download(
        repo_id=model_id,
        local_dir=str(save_dir),
        local_dir_use_symlinks=False,
        token=token,
        resume_download=True,
    )
    print(f"[model] Successfully downloaded {model_id} to {save_dir}")


def main():
    parser = argparse.ArgumentParser(description="Prepare datasets and models for DarwinLM.")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--make-smoke-assets", action="store_true", help="Create tiny offline Llama model & fallback data.")
    parser.add_argument("--smoke-model-dir", type=str, default="./models/tiny-llama-smoke")
    parser.add_argument("--download-datasets", action="store_true", help="Download WikiText-2, FineWeb-Edu subset, and C4.")
    parser.add_argument("--fineweb-docs", type=int, default=4000, help="Number of calibration documents to cache (~4M tokens).")
    parser.add_argument("--download-model", type=str, default=None, help="Optional HF model ID (e.g. Qwen/Qwen2.5-7B-Instruct).")
    parser.add_argument("--model-save-dir", type=str, default=None, help="Target folder for --download-model.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if args.download_datasets:
        download_datasets(data_dir, fineweb_docs=args.fineweb_docs)
    if args.make_smoke_assets:
        make_smoke_assets(data_dir, Path(args.smoke_model_dir))
    if args.download_model:
        target = Path(args.model_save_dir) if args.model_save_dir else Path("./models") / args.download_model.split("/")[-1]
        download_hf_model(args.download_model, target)


if __name__ == "__main__":
    main()

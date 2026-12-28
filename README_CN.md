# DarwinLM 昇腾 NPU / GPU 一键启动指南

本仓库基于 **DarwinLM (COLM 2026)** 官方开源实现进行了**跨硬件与单卡低显存适配**：
- **自动识别硬件后端**：原生兼容**华为昇腾 NPU (`torch_npu` / CANN)**、**NVIDIA GPU (`CUDA`)** 以及 **CPU**；
- **单卡低显存运行 (`--low_mem_eval`)**：无需原版 5~6 张 80G A100，单张 64G 昇腾 910B/910C（甚至在共用芯片剩余显存上）即可跑通完整流程；
- **自动对齐剪枝维度**：根据任意 Llama / Qwen 模型的 `config.json` 自动计算与 `head_dim` 及昇腾 Cube（128 倍数）对齐的剪枝档位；
- **一键下载与离线运行**：内置国内镜像自动切换 (`hf-mirror.com`) 与流式采样缓存（仅下载 ~30MB 核心校准数据，避免拉取 27GB 全量包）。

---

## 三步一键启动（在新服务器上直接复制执行）

### 第 1 步：检查 / 安装依赖（自动保护已有 `torch_npu` 或 `CUDA` 环境）

```bash
git clone https://github.com/HugoZhao-ai/DarwinLM.git
cd DarwinLM
bash scripts/setup_env.sh
```

### 第 2 步：一键下载数据集（及可选下载开源教师模型）

```bash
# 仅下载 WikiText-2 / FineWeb-Edu 采样集 / C4 验证集，并生成离线冒烟小模型
bash scripts/download_data.sh

# 若服务器本身还没有教师模型，可一条命令顺带下载（例如 Qwen2.5-7B-Instruct 或 Llama-3.1-8B）：
MODEL_ID="Qwen/Qwen2.5-7B-Instruct" bash scripts/download_data.sh
# 若需下载受限仓库（如 meta-llama/Llama-3.1-8B），传入 HF_TOKEN：
# HF_TOKEN="hf_xxx" MODEL_ID="meta-llama/Llama-3.1-8B" bash scripts/download_data.sh
```

> 若新服务器无法直连 `huggingface.co`，脚本会自动切换到 `https://hf-mirror.com`；也可手动指定 `HF_ENDPOINT=https://hf-mirror.com`。

### 第 3 步：一键运行（冒烟测试 / 真模型快速验证 / 正式搜索）

#### A. 1 分钟全流程冒烟测试（显存占用 < 1GB，可在繁忙芯片上共用验证）
```bash
# 昇腾指定单卡（例如 0 号或 1 号卡）：
ASCEND_RT_VISIBLE_DEVICES=0 bash scripts/run_oneclick.sh smoke

# NVIDIA GPU 指定单卡：
# CUDA_VISIBLE_DEVICES=0 bash scripts/run_oneclick.sh smoke
```

#### B. 真实大模型快速闭环验证（约 15~30 分钟跑完 7B/8B/9B 全流程）
```bash
ASCEND_RT_VISIBLE_DEVICES=0 MODEL_PATH="./models/Qwen2.5-7B-Instruct" bash scripts/run_oneclick.sh quick-llm
```

#### C. 论文级完整进化搜索
```bash
ASCEND_RT_VISIBLE_DEVICES=0 MODEL_PATH="./models/Llama-3.1-8B" bash scripts/run_oneclick.sh full
```

---

## 输出产物说明

每次运行都会在 `outputs/<模式>-<时间戳>/` 下生成结构化结果：
- `db/`：阶段一通过 FastOBC 二阶海森矩阵构建的逐层多档位候选权重库（`0.pth .. K.pth`）；
- `search/best_config.txt`：阶段二进化搜索胜出的**非均匀逐层最优剪枝档位配置**；
- `search/search_summary.json`：搜索超参、KL 适应度与评测集困惑度（PPL）完整记录；
- `exported_model/`：阶段三按 `best_config.txt` 拼接导出的标准 HuggingFace 模型与 `export_summary.json`（可直接送入 `vllm-ascend` 或 `lm-evaluation-harness` 评测吞吐与下游准确率）。

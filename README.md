---
language:
- en
license: mit
tags:
- code
- javascript
- typescript
- deepseek
- causal-lm
- text-generation
- fine-tuned
- lora
base_model: deepseek-ai/deepseek-coder-1.3b-instruct
pipeline_tag: text-generation
library_name: transformers
datasets:
- custom
---

# Cheri ML 1.3B - DeepSeek Fine-Tuned Model

**A custom-trained DeepSeek Coder 1.3B model for HeyS Salad codebase**

> 📦 **Model weights hosted on HuggingFace**: [HeySalad/Cheri-ML-1.3B](https://huggingface.co/HeySalad/Cheri-ML-1.3B)

---

## Overview

Fine-tuned version of [DeepSeek Coder 1.3B](https://huggingface.co/deepseek-ai/deepseek-coder-1.3b-instruct) trained on the heysalad-payme JavaScript/TypeScript codebase.

| Property | Value |
|----------|-------|
| **Base Model** | DeepSeek Coder 1.3B Instruct |
| **Fine-tuning Method** | QLoRA (4-bit + LoRA) |
| **Training Data** | 6,581 JS/TS examples from heysalad-payme |
| **Training Time** | 6 hours 16 minutes |
| **Final Loss** | 0.238 (56% improvement) |
| **Model Size** | 1.1 GB |
| **Training Cost** | $6.30 (AWS ml.g5.xlarge) |

---

## Quick Start

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model = AutoModelForCausalLM.from_pretrained(
    "HeySalad/Cheri-ML-1.3B",
    trust_remote_code=True,
    torch_dtype=torch.float16,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("HeySalad/Cheri-ML-1.3B", trust_remote_code=True)

prompt = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
Write a React component for a payment form

### Response:
"""

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=512, temperature=0.7)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

---

## Repository Structure

```
Cheri-ML-1.3B/
├── training/
│   ├── train.py                    ← SageMaker training script
│   ├── extract_training_data.py    ← Data extraction from codebase
│   ├── requirements.txt            ← Python dependencies
│   └── training_data.json          ← 6,581 training examples
├── model_config.json               ← Model architecture config
├── tokenizer_config.json           ← Tokenizer config
├── README.md                       ← This file
└── TRAINING_REPORT.md              ← Detailed training metrics
```

> Model weights (`model.safetensors`, 1.1GB) are on [HuggingFace](https://huggingface.co/HeySalad/Cheri-ML-1.3B)

---

## Training Configuration

### LoRA

```
Rank (r):       16      Alpha: 32
Dropout:        0.05    Bias:  none
Target:         q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
```

### Hyperparameters

```
Epochs:         3       Batch Size:   2
Grad Accum:     4       LR:           2e-4
Scheduler:      Cosine  Optimizer:    paged_adamw_8bit
Max Seq Len:    2048    FP16:         Enabled
```

### Hardware

```
Instance:  AWS ml.g5.xlarge
GPU:       1x NVIDIA A10G (24GB VRAM)
Cost:      $6.30 total
```

---

## Training Results

```
Epoch 0.49  → Loss 0.539
Epoch 1.08  → Loss 0.359
Epoch 2.43  → Loss 0.238  ← Best
Epoch 2.86  → Loss 0.246  ← Final
```

**56% loss reduction over 3 epochs.**

---

## Retraining

```bash
# 1. Extract new data
cd training
python extract_training_data.py /path/to/updated-repo

# 2. Launch on SageMaker
python train.py

# 3. Download when complete
aws s3 cp s3://your-bucket/output/model.tar.gz ./
tar -xzf model.tar.gz
```

---

## License

Copyright (C) 2026 HeySalad Inc.

Licensed under the GNU Affero General Public License v3.0 only (AGPL-3.0-only). See [LICENSE](LICENSE) and [NOTICE](NOTICE). If you run a modified version of this software to provide a network service, the AGPL requires you to offer its users the corresponding source code. Versions published before this change remain under their previous licence.

---

**Training Date:** February 20, 2026 | **Cost:** $6.30 | **Status:** ✅ Production Ready

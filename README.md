# Local LLM Fine-Tuning with QLoRA (Low-VRAM Setup)

This repository demonstrates **end-to-end local fine-tuning of a small Large Language Model (LLM)** using **QLoRA** on **low-VRAM GPUs (4GB class)**.
The setup is designed to be **stable, reproducible, and beginner-friendly**, while still following **industry-grade practices**.

The project walks through:

* Loading a quantized LLM locally
* Preparing an instruction-tuning dataset
* Fine-tuning using LoRA + 4-bit quantization
* Handling low-VRAM constraints safely

---

## 🧠 Model Used

* **Base Model:** `Qwen/Qwen3-0.6B`
You can also use `Qwen2.5-1.5B-Instruct`)

---

## 💻 Hardware Assumptions

Tested and designed for:

* GPU: **NVIDIA GTX 1650 / 1650 Ti (4GB VRAM)**
* CUDA-enabled system
* Sufficient system RAM (16GB+ recommended)

⚠️ FP16/BF16 AMP training is **not reliable** on GTX-class GPUs. This project uses **FP32 training + QLoRA** for stability.

---

## 📦 Tech Stack

* Python 3.10+
* PyTorch (CUDA enabled)
* HuggingFace Transformers
* Datasets
* PEFT (LoRA)
* TRL (SFTTrainer)
* bitsandbytes (4-bit quantization)

---

## 📂 Project Structure

```text
.
├── load_model.py        # Sanity check: load model in 4-bit
├── prepare_data.py      # Dataset loading + formatting
├── train.py             # QLoRA fine-tuning script
├── model                # Saved LoRA adapter (after training)
└── README.md
```

---

## 1️⃣ Model Sanity Check

Before training, verify that the model can be loaded safely in 4-bit.

```bash
python load_model.py
```

What this does:

* Loads Qwen in **4-bit NF4**
* Automatically maps layers to GPU/CPU
* Prints GPU name and VRAM usage

Expected:

* ~1–1.2 GB VRAM usage
* No CUDA OOM

---

## 2️⃣ Dataset Preparation

We use the **Alpaca instruction dataset** for instruction tuning.

```bash
python prepare_data.py
```

What happens:

* Loads `tatsu-lab/alpaca`
* Selects a subset (default: 3000 samples)
* Converts each example into:

```text
### Instruction:
...

### Response:
...
```

* Splits into **train / validation (90/10)**
* Prints a sample example for inspection

You can scale data by changing:

```python
NUM_SAMPLES = 3000  # → 5000 / 8000 / 10000
```

---

## 3️⃣ Fine-Tuning with QLoRA

Training is done using **LoRA + 4-bit quantization**.

```bash
python train.py
```

### Key Training Characteristics

* **Quantization:** 4-bit NF4 (base model frozen)
* **Trainable params:** ~0.5% (LoRA adapters)
* **Precision:** FP32 (stable on GTX)
* **Batch size:** 1
* **Gradient accumulation:** 8
* **Epochs:** 2
* **Evaluation:** Disabled during training (low-VRAM safety)

This avoids:

* AMP / BF16 crashes
* Late-epoch CUDA OOM
* Memory fragmentation

---

## 🧩 LoRA Configuration

```python
LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
)
```

Why this works well:

* Small rank → low memory
* Targets attention layers → high impact
* Stable convergence for instruction tuning

---

## 💾 Output

After training, the output directory contains:

```text
model-local-updated/
├── adapter_config.json
├── adapter_model.safetensors
└── trainer_state.json (optional)
```

This is **NOT a full model** — it is a **LoRA adapter**.

To use it:

* Load base Qwen model
* Attach LoRA adapter with `PeftModel.from_pretrained`

This allows:

* Training on one machine
* Inference on another
* Sharing adapters easily

---

## 🧪 Testing the Fine-Tuned Model

To test:

1. Load the base model in 4-bit
2. Load the LoRA adapter
3. Run generation with instruction prompts

Compare:

* Base model vs fine-tuned model
* Instruction following
* Output structure and consistency

---

## ⚠️ Common Pitfalls (and Fixes)

### CUDA OOM during training

* Reduce `MAX_SEQ_LEN` (512 → 384 or 256)
* Reduce epochs (3 → 2)
* Disable evaluation during training

### FP16 / BF16 errors

* GTX GPUs do **not** support BF16
* Do **not** use AMP (`fp16=True`) locally

### Training stalls in later epochs

* Memory fragmentation
* Use fewer epochs or CPU offloading

---

## 🚀 Next Steps

Once the pipeline works:

* Increase dataset size (5k–8k)
* Switch from Alpaca to **custom or Gen-Z style data**
* Merge LoRA with base model (optional)
* Move training to cloud GPUs for FP16 speed

---

## 📌 Key Takeaway

> **QLoRA + FP32 training is the most reliable way to fine-tune LLMs on low-VRAM GPUs.**

This repo provides a clean, real-world foundation you can build on for:

* Domain-specific assistants
* Style/persona tuning
* Research experiments

---

Happy fine-tuning 🚀

# ViSoBERT Sentiment Analysis Pipeline

> **Multitask Learning for Vietnamese Sentiment Analysis with Few-shot/Zero-shot Learning**

This pipeline implements adaptive learning for sentiment analysis using the [ViSoBERT](https://huggingface.co/uitnlp/visobert) pretrained transformer model by UITNLP. It's specifically designed for **small datasets (<2k entries)** using parameter-efficient fine-tuning and multitask learning strategies.

---

## 📋 Table of Contents

1. [Overview](#overview)
2. [Pipeline Architecture](#pipeline-architecture)
3. [Step-by-Step Explanation](#step-by-step-explanation)
4. [Installation](#installation)
5. [Usage](#usage)
6. [Key Features](#key-features)
7. [Configuration Options](#configuration-options)
8. [References](#references)

---

## Overview

### What is this pipeline?

This pipeline provides a complete solution for Vietnamese sentiment analysis that works effectively even with **very small labeled datasets** (fewer than 2,000 samples). It achieves this through:

| Strategy | Description |
|----------|-------------|
| **Zero-shot Learning** | Classify sentiment without any labeled data using prompt-based masked language modeling |
| **Few-shot Fine-tuning** | Efficiently adapt the model with minimal labeled examples using LoRA adapters |
| **Multitask Learning** | Combine sentiment classification with auxiliary MLM loss for better generalization |

### Why ViSoBERT?

ViSoBERT (Vietnamese Social BERT) is specifically pretrained for Vietnamese social media text, making it ideal for sentiment analysis tasks. Key advantages:

- 🇻🇳 **Vietnamese-optimized**: Pretrained on Vietnamese social media corpora
- 📱 **Social media focus**: Handles informal language, abbreviations, and emoticons
- 🏆 **State-of-the-art**: Top performance on Vietnamese NLP benchmarks
- 🔧 **XLM-R architecture**: Compatible with standard Transformers ecosystem

---

## Pipeline Architecture

### High-Level Overview

```mermaid
flowchart TB
    subgraph Input["📥 Input Data"]
        A1["Unlabeled Texts<br/>(Zero-shot)"]
        A2["Labeled CSV < 2k<br/>(Few-shot)"]
    end

    subgraph Preprocessing["⚙️ Preprocessing"]
        B1["Tokenization<br/>(uitnlp/visobert)"]
        B2["Data Collation<br/>(Classification + MLM)"]
    end

    subgraph Model["🧠 ViSoBERT Model"]
        C["XLM-R Encoder<br/>+ LoRA Adapters"]
    end

    subgraph ZeroShot["🎯 Zero-Shot Path"]
        Z1["Prompt Template<br/>'Nội dung: {text}<br/>Cảm xúc là [MASK]'"]
        Z2["MLM Head"]
        Z3["Verbalizer Scoring"]
        Z4["Label Prediction"]
    end

    subgraph FewShot["📚 Few-Shot Path"]
        F1["Classification Head<br/>(3 labels)"]
        F2["Auxiliary MLM Head<br/>(optional)"]
        F3["Combined Loss<br/>CE + λ·MLM"]
        F4["Training Loop<br/>+ Early Stopping"]
    end

    subgraph Output["📤 Output"]
        O1["Zero-shot<br/>Predictions TSV"]
        O2["Fine-tuned Model<br/>+ Metrics"]
    end

    A1 --> Z1
    Z1 --> B1
    B1 --> C
    C --> Z2
    Z2 --> Z3
    Z3 --> Z4
    Z4 --> O1

    A2 --> B1
    B1 --> B2
    B2 --> C
    C --> F1
    C --> F2
    F1 --> F3
    F2 --> F3
    F3 --> F4
    F4 --> O2

    style Input fill:#e1f5fe
    style Preprocessing fill:#fff3e0
    style Model fill:#f3e5f5
    style ZeroShot fill:#e8f5e9
    style FewShot fill:#fce4ec
    style Output fill:#e0f2f1
```

### Detailed Model Architecture

```mermaid
flowchart TB
    subgraph Encoder["Shared XLM-R Encoder (ViSoBERT)"]
        direction TB
        E1["Embedding Layer<br/>(Vocab: 250k tokens)"]
        E2["Transformer Blocks × 12<br/>+ LoRA Adapters on Q,K,V"]
        E3["Hidden States<br/>(768 dimensions)"]
        E1 --> E2 --> E3
    end

    subgraph Heads["Task-Specific Heads"]
        direction LR
        subgraph CLS["Classification"]
            C1["[CLS] Token"]
            C2["Dropout (0.1)"]
            C3["Linear (768→3)"]
            C4["Softmax"]
            C1 --> C2 --> C3 --> C4
        end
        
        subgraph MLM["Masked LM (Auxiliary)"]
            M1["All Tokens"]
            M2["LM Head<br/>(tied weights)"]
            M3["Vocab Logits"]
            M1 --> M2 --> M3
        end
    end

    subgraph Loss["Loss Computation"]
        L1["CE Loss<br/>(Classification)"]
        L2["CE Loss<br/>(MLM, masked only)"]
        L3["Total Loss =<br/>L_cls + λ · L_mlm"]
        L1 --> L3
        L2 --> L3
    end

    E3 --> CLS
    E3 --> MLM
    CLS --> L1
    MLM --> L2

    style Encoder fill:#e3f2fd
    style Heads fill:#fff8e1
    style Loss fill:#ffebee
```

### Training Flow

```mermaid
sequenceDiagram
    participant D as Dataset
    participant C as DataCollator
    participant M as MultitaskModel
    participant O as Optimizer
    participant E as Evaluator

    Note over D,E: Few-Shot Training Loop
    
    loop For each epoch
        D->>C: Batch of (text, label)
        C->>C: Tokenize for Classification
        C->>C: Create MLM masks
        C->>M: {input_ids, labels, mlm_input_ids, mlm_labels}
        
        M->>M: Forward pass (encoder)
        M->>M: Classification logits
        M->>M: MLM logits (if enabled)
        M->>M: Compute combined loss
        
        M->>O: Backpropagate gradients
        O->>M: Update LoRA parameters
        
        alt Every N steps
            M->>E: Evaluate on validation
            E->>E: Compute F1, Accuracy
            E-->>M: Early stop if no improvement
        end
    end
    
    M->>D: Save best model
```

---

## Step-by-Step Explanation

### Step 0: Dependencies and Setup

The pipeline uses the following key libraries:

```
transformers    - HuggingFace Transformers for model architecture
peft            - Parameter-Efficient Fine-Tuning (LoRA)
datasets        - HuggingFace Datasets for data loading
torch           - PyTorch for deep learning
scikit-learn    - Metrics and cross-validation
```

**Why these choices?**
- `transformers` provides standardized access to ViSoBERT
- `peft` enables training with ~0.1% of parameters, crucial for small datasets
- `datasets` handles efficient data loading and preprocessing

---

### Step 1: Configuration Management

```python
@dataclass
class PipelineConfig:
    model_name: str = "uitnlp/visobert"      # Pretrained model
    label_list: List[str] = ["negative", "neutral", "positive"]
    lora_r: int = 8                           # LoRA rank
    multitask_mlm: bool = True                # Enable auxiliary MLM
    mlm_weight: float = 0.2                   # λ in loss formula
```

**Key Parameters for Small Datasets:**

| Parameter | Recommended | Why |
|-----------|-------------|-----|
| `lora_r` | 4-16 | Lower rank = fewer parameters to learn |
| `multitask_mlm` | True | Regularizes encoder, prevents overfitting |
| `mlm_weight` | 0.1-0.3 | Balance between tasks |
| `k_folds` | 3-5 | Robust evaluation with limited data |

---

### Step 2: Zero-Shot Classification

Zero-shot learning reformulates sentiment classification as a **cloze task**:

```
Input:  "Sản phẩm này rất tệ, tôi không hài lòng"
Prompt: "Nội dung: Sản phẩm này rất tệ, tôi không hài lòng
         Cảm xúc của văn bản là <mask>."
```

**Verbalizers** map labels to Vietnamese words:

```python
LABEL_VERBALIZERS = {
    "negative": ["tiêu_cực", "buồn", "tệ", "xấu"],
    "neutral":  ["bình_thường", "trung_lập"],
    "positive": ["tích_cực", "vui", "tốt", "đẹp"]
}
```

**Scoring Process:**

```mermaid
flowchart LR
    A["Input + Template"] --> B["MLM Prediction<br/>at [MASK]"]
    B --> C["Get logits for<br/>verbalizer tokens"]
    C --> D["LogSumExp<br/>per label"]
    D --> E["Argmax =<br/>Predicted Label"]
    
    style A fill:#e3f2fd
    style E fill:#c8e6c9
```

---

### Step 3: Multitask Model Architecture

The custom `MultitaskViSoBERT` model combines two objectives:

**1. Classification Task (Primary)**
- Uses [CLS] token representation
- Projects to 3-class sentiment labels
- Cross-entropy loss

**2. MLM Task (Auxiliary)**
- Randomly masks 15% of tokens
- Predicts original tokens
- Cross-entropy loss (ignored for non-masked)

**Combined Loss:**
```
L_total = L_classification + λ × L_MLM
```

Where λ (default: 0.2) controls the auxiliary task's influence.

**Why Multitask Learning?**
- Prevents catastrophic forgetting of pretrained knowledge
- Acts as implicit regularization
- Improves generalization on small datasets
- Keeps the encoder "warm" with language modeling

---

### Step 4: Data Processing

**Input Format (CSV):**
```csv
text,label
"Dịch vụ tuyệt vời, nhân viên nhiệt tình",positive
"Giao hàng chậm quá, thất vọng",negative
"Sản phẩm bình thường",neutral
```

**DataCollator creates:**
1. **Classification batch**: `{input_ids, attention_mask, labels}`
2. **MLM batch**: `{mlm_input_ids, mlm_attention_mask, mlm_labels}`

The same texts are used for both tasks, maximizing data efficiency.

---

### Step 5: LoRA Fine-Tuning

**Why LoRA (Low-Rank Adaptation)?**

| Full Fine-tuning | LoRA |
|------------------|------|
| Updates all 278M parameters | Updates only ~0.3M parameters |
| Prone to overfitting on small data | Inherently regularized |
| Requires large GPU memory | Memory efficient |
| Risk of catastrophic forgetting | Preserves pretrained knowledge |

**LoRA Configuration:**
```python
LoraConfig(
    r=8,                        # Rank (lower = fewer params)
    lora_alpha=16,              # Scaling factor
    lora_dropout=0.1,           # Dropout for regularization
    target_modules=["query", "key", "value"]  # Attention layers
)
```

**Parameter Efficiency:**
```
Original model:  278,000,000 parameters
LoRA adapters:       300,000 parameters (0.1%)
Trainable:       Classification head + LoRA = ~400,000 total
```

---

### Step 6: Training and Evaluation

**Training Loop Features:**

1. **Early Stopping**: Prevents overfitting by monitoring validation F1
2. **Best Model Selection**: Saves model with highest macro F1
3. **K-Fold CV**: Robust evaluation for small datasets

**Metrics:**
- **Accuracy**: Overall correctness
- **Macro F1**: Average F1 across all classes (handles imbalance)
- **Weighted F1**: F1 weighted by class frequency

---

## Installation

### Requirements

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### GPU Support (Recommended)

```bash
# For CUDA 11.8
pip install torch --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

---

## Usage

### Zero-Shot Classification (No Training Data Needed)

```bash
# Create a text file with one sentence per line
echo "Sản phẩm này rất tốt, tôi rất hài lòng" > texts.txt
echo "Dịch vụ tệ quá, không bao giờ quay lại" >> texts.txt
echo "Bình thường, không có gì đặc biệt" >> texts.txt

# Run zero-shot classification
python visobert_sentiment_pipeline.py \
    --mode zero-shot \
    --texts_file texts.txt \
    --output_dir outputs/zero_shot
```

### Few-Shot Fine-Tuning (With Small Dataset)

```bash
# Basic training
python visobert_sentiment_pipeline.py \
    --mode few-shot \
    --train_csv data/train.csv \
    --val_csv data/val.csv \
    --output_dir outputs/fewshot

# With multitask MLM (recommended for <2k samples)
python visobert_sentiment_pipeline.py \
    --mode few-shot \
    --train_csv data/train.csv \
    --multitask_mlm \
    --mlm_weight 0.2 \
    --epochs 15 \
    --output_dir outputs/multitask

# K-Fold Cross-Validation
python visobert_sentiment_pipeline.py \
    --mode few-shot \
    --train_csv data/all_data.csv \
    --k_folds 5 \
    --multitask_mlm \
    --output_dir outputs/kfold
```

### Inference with Fine-Tuned Model

```python
from transformers import AutoTokenizer
import torch

# Load fine-tuned model
model_path = "outputs/fewshot/run/best_model"
tokenizer = AutoTokenizer.from_pretrained(model_path)

# For inference, load the saved model checkpoint
# (Implementation depends on your deployment needs)
```

---

## Key Features

### 1. Parameter-Efficient Fine-Tuning

```mermaid
pie title "Parameter Distribution"
    "Frozen Encoder" : 99.9
    "LoRA Adapters" : 0.08
    "Classification Head" : 0.02
```

### 2. Multitask Learning Benefits

| Dataset Size | Without MLM Aux | With MLM Aux |
|--------------|-----------------|--------------|
| 100 samples  | High variance, overfitting | More stable |
| 500 samples  | Moderate performance | Better generalization |
| 2000 samples | Good performance | Slight improvement |

### 3. Zero-Shot Capabilities

No training required! Leverage ViSoBERT's pretrained knowledge directly.

---

## Configuration Options

### Command Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--mode` | Required | `zero-shot` or `few-shot` |
| `--model_name` | `uitnlp/visobert` | HuggingFace model ID |
| `--train_csv` | - | Training data path |
| `--val_csv` | - | Validation data path |
| `--texts_file` | - | Input texts for zero-shot |
| `--max_length` | 192 | Max sequence length |
| `--batch_size` | 16 | Training batch size |
| `--epochs` | 10 | Number of training epochs |
| `--lr` | 2e-5 | Learning rate |
| `--lora_r` | 8 | LoRA rank |
| `--multitask_mlm` | False | Enable auxiliary MLM |
| `--mlm_weight` | 0.2 | MLM loss weight |
| `--k_folds` | 0 | K-fold CV (0=disabled) |
| `--patience` | 3 | Early stopping patience |
| `--output_dir` | `outputs/visobert_sentiment` | Output directory |

---

## References

### Model & Methods

1. **ViSoBERT**: [UITNLP/visobert](https://huggingface.co/uitnlp/visobert) - Vietnamese Social BERT
2. **LoRA**: [Hu et al., 2021](https://arxiv.org/abs/2106.09685) - Low-Rank Adaptation of Large Language Models
3. **Pattern-Exploiting Training**: [Schick & Schütze, 2021](https://arxiv.org/abs/2009.07118) - Few-shot text classification

### Libraries

- [HuggingFace Transformers](https://huggingface.co/docs/transformers)
- [PEFT Library](https://huggingface.co/docs/peft)
- [HuggingFace Datasets](https://huggingface.co/docs/datasets)

---

## License

This pipeline is provided for educational and research purposes. Please refer to the ViSoBERT model card for licensing information regarding the pretrained model.

---

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

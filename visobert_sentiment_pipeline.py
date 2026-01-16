#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
VISOBERT SENTIMENT ANALYSIS PIPELINE
================================================================================
Title: Few-shot/Zero-shot Multitask Sentiment Analysis with ViSoBERT (UITNLP)

Description:
    This pipeline implements adaptive learning for sentiment analysis using
    the ViSoBERT pretrained transformer model. It supports:
    
    1. Zero-shot sentiment classification via prompt-based masked LM inference
    2. Few-shot PEFT (LoRA) fine-tuning for sequence classification
    3. Multitask learning with auxiliary MLM loss to stabilize training on <2k samples
    
Pretrained Model: uitnlp/visobert
    - Vietnamese social-media optimized masked language model
    - Built on XLM-R architecture
    - State-of-the-art for Vietnamese NLP tasks

Author: Auto-generated pipeline
Date: January 2026
================================================================================
"""

# ==============================================================================
# STEP 0: IMPORTS AND DEPENDENCIES
# ==============================================================================
# Core Python libraries
import os
import math
import argparse
import random
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any

# Deep Learning frameworks
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Scikit-learn for metrics and cross-validation
from sklearn.metrics import (
    accuracy_score, 
    f1_score, 
    precision_score, 
    recall_score,
    classification_report,
    confusion_matrix
)
from sklearn.model_selection import StratifiedKFold

# Hugging Face ecosystem
from datasets import load_dataset, Dataset, DatasetDict, ClassLabel
from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModelForMaskedLM,
    XLMRobertaModel,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    DataCollatorForLanguageModeling,
    PreTrainedModel,
    PretrainedConfig,
    TrainerCallback,
    set_seed,
    EarlyStoppingCallback,
)
from transformers.models.roberta.modeling_roberta import RobertaLMHead

# PEFT for parameter-efficient fine-tuning
from peft import (
    LoraConfig, 
    get_peft_model, 
    TaskType,
    PeftModel
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ==============================================================================
# STEP 1: CONFIGURATION AND ARGUMENT PARSING
# ==============================================================================
"""
PIPELINE STEP 1: Configuration Setup

This step defines all configurable parameters for the pipeline:
- Model configuration (pretrained model path, max sequence length)
- Training hyperparameters (learning rate, batch size, epochs)
- LoRA parameters for efficient fine-tuning
- Multitask learning settings
"""

@dataclass
class PipelineConfig:
    """
    Configuration class for the sentiment analysis pipeline.
    
    Attributes:
        model_name: HuggingFace model identifier for ViSoBERT
        label_list: Ordered list of sentiment labels
        max_length: Maximum sequence length for tokenization
        batch_size: Training and evaluation batch size
        epochs: Number of training epochs
        learning_rate: Learning rate for optimizer
        weight_decay: L2 regularization coefficient
        seed: Random seed for reproducibility
        lora_r: LoRA rank (lower = fewer parameters)
        lora_alpha: LoRA scaling factor
        lora_dropout: Dropout rate for LoRA layers
        multitask_mlm: Enable auxiliary MLM task
        mlm_weight: Weight for MLM loss in total loss
        mlm_probability: Probability of masking tokens for MLM
        k_folds: Number of folds for cross-validation (0 = no CV)
        patience: Early stopping patience
    """
    # Model settings
    model_name: str = "uitnlp/visobert"
    label_list: List[str] = field(default_factory=lambda: ["negative", "neutral", "positive"])
    max_length: int = 192
    
    # Training hyperparameters
    batch_size: int = 16
    epochs: int = 10
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    seed: int = 42
    
    # LoRA configuration for parameter-efficient fine-tuning
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    
    # Multitask learning settings
    multitask_mlm: bool = True
    mlm_weight: float = 0.2
    mlm_probability: float = 0.15
    
    # Validation settings
    k_folds: int = 0  # 0 = no cross-validation
    patience: int = 3
    
    # Output settings
    output_dir: str = "outputs/visobert_sentiment"


def parse_arguments() -> argparse.Namespace:
    """
    Parse command-line arguments for the pipeline.
    
    Returns:
        Parsed arguments namespace
    """
    parser = argparse.ArgumentParser(
        description="ViSoBERT Sentiment Analysis Pipeline with Multitask Learning",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Zero-shot inference
    python visobert_sentiment_pipeline.py --mode zero-shot --texts_file data/texts.txt

    # Few-shot fine-tuning with multitask MLM
    python visobert_sentiment_pipeline.py --mode few-shot \\
        --train_csv data/train.csv --val_csv data/val.csv \\
        --multitask_mlm --epochs 10

    # K-fold cross-validation
    python visobert_sentiment_pipeline.py --mode few-shot \\
        --train_csv data/all_data.csv --k_folds 5 --multitask_mlm
        """
    )
    
    # Mode selection
    parser.add_argument(
        "--mode", 
        choices=["zero-shot", "few-shot"], 
        required=True,
        help="Pipeline mode: zero-shot (prompt-based) or few-shot (fine-tuning)"
    )
    
    # Model settings
    parser.add_argument("--model_name", default="uitnlp/visobert", help="Pretrained model ID")
    parser.add_argument("--label_list", nargs="+", default=["negative", "neutral", "positive"])
    parser.add_argument("--max_length", type=int, default=192)
    
    # Data inputs
    parser.add_argument("--train_csv", type=str, help="Training CSV (columns: text, label)")
    parser.add_argument("--val_csv", type=str, help="Validation CSV (columns: text, label)")
    parser.add_argument("--texts_file", type=str, help="Text file for zero-shot (one per line)")
    
    # Training hyperparameters
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2e-5, dest="learning_rate")
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    
    # LoRA settings
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
    
    # Multitask settings
    parser.add_argument("--multitask_mlm", action="store_true", help="Enable auxiliary MLM loss")
    parser.add_argument("--mlm_weight", type=float, default=0.2)
    
    # Validation
    parser.add_argument("--k_folds", type=int, default=0, help="K-fold CV (0 = disabled)")
    parser.add_argument("--patience", type=int, default=3)
    
    # Output
    parser.add_argument("--output_dir", default="outputs/visobert_sentiment")
    
    return parser.parse_args()


def set_all_seeds(seed: int) -> None:
    """
    Set random seeds for reproducibility across all libraries.
    
    Args:
        seed: Random seed value
    """
    set_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    logger.info(f"All random seeds set to {seed}")


# ==============================================================================
# STEP 2: ZERO-SHOT SENTIMENT CLASSIFICATION
# ==============================================================================
"""
PIPELINE STEP 2: Zero-Shot Sentiment Classification

This step implements prompt-based zero-shot classification using:
- Template-based prompts with masked tokens
- Verbalizers (label words) mapping to sentiment labels
- Masked Language Model inference to score labels

Zero-shot learning allows classification without any labeled training data
by leveraging the pretrained model's language understanding capabilities.
"""

# Vietnamese prompt template for zero-shot classification
ZERO_SHOT_TEMPLATE = "Nội dung: {text}\nCảm xúc của văn bản là <mask>."

# Verbalizers: mapping labels to Vietnamese words the model may predict
LABEL_VERBALIZERS = {
    "negative": ["tiêu_cực", "buồn", "tệ", "xấu", "ghét", "thất_vọng", "tức"],
    "neutral": ["bình_thường", "trung_lập", "bình_tĩnh", "tạm"],
    "positive": ["tích_cực", "vui", "tốt", "đẹp", "thích", "tuyệt_vời", "hay"],
}


class ZeroShotClassifier:
    """
    Zero-shot sentiment classifier using prompted Masked Language Model.
    
    This classifier reformulates sentiment classification as a cloze task:
    1. Wrap input text in a Vietnamese template with <mask> token
    2. Get MLM predictions for the mask position
    3. Score each label by aggregating probabilities of its verbalizers
    4. Return the label with highest aggregate score
    """
    
    def __init__(
        self, 
        model_name: str,
        label_list: List[str],
        verbalizers: Dict[str, List[str]],
        max_length: int = 192,
        device: Optional[str] = None
    ):
        """
        Initialize the zero-shot classifier.
        
        Args:
            model_name: HuggingFace model identifier
            label_list: List of sentiment labels
            verbalizers: Mapping of labels to verbalizer words
            max_length: Maximum sequence length
            device: Computation device (cuda/cpu)
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.label_list = label_list
        self.verbalizers = verbalizers
        self.max_length = max_length
        
        logger.info(f"Loading tokenizer and model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModelForMaskedLM.from_pretrained(model_name).to(self.device)
        self.model.eval()
        
        # Pre-compute verbalizer token IDs for efficient inference
        self.label_token_ids = self._build_verbalizer_ids()
        logger.info(f"Zero-shot classifier initialized on {self.device}")
    
    def _build_verbalizer_ids(self) -> Dict[str, List[int]]:
        """
        Convert verbalizer words to token IDs.
        
        Returns:
            Dictionary mapping labels to lists of token IDs
        """
        label_ids = {}
        for label, words in self.verbalizers.items():
            token_ids = []
            for word in words:
                tokens = self.tokenizer.tokenize(word)
                if tokens:
                    # Use first subword token for multi-token words
                    token_id = self.tokenizer.convert_tokens_to_ids(tokens[0])
                    if token_id is not None:
                        token_ids.append(token_id)
            label_ids[label] = list(set(token_ids))
            logger.debug(f"Label '{label}': {len(label_ids[label])} verbalizer tokens")
        return label_ids
    
    @torch.no_grad()
    def predict(self, texts: List[str]) -> List[Dict[str, Any]]:
        """
        Perform zero-shot sentiment classification on a list of texts.
        
        Args:
            texts: List of input texts to classify
            
        Returns:
            List of prediction dictionaries containing:
                - text: Original input text
                - prediction: Predicted label
                - scores: Per-label scores
                - confidence: Confidence of prediction
        """
        results = []
        mask_token_id = self.tokenizer.mask_token_id
        
        for text in texts:
            # Step 2.1: Apply prompt template
            prompt = ZERO_SHOT_TEMPLATE.format(text=text)
            
            # Step 2.2: Tokenize and find mask position
            encoding = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_length,
                padding=True
            ).to(self.device)
            
            # Find mask token position
            input_ids = encoding["input_ids"]
            mask_positions = (input_ids == mask_token_id).nonzero(as_tuple=False)
            
            if mask_positions.numel() == 0:
                logger.warning(f"No mask token found in prompt for text: {text[:50]}...")
                results.append({
                    "text": text,
                    "prediction": None,
                    "scores": {},
                    "confidence": 0.0
                })
                continue
            
            mask_pos = mask_positions[0, 1].item()
            
            # Step 2.3: Get MLM predictions
            outputs = self.model(**encoding)
            logits = outputs.logits  # Shape: [batch, seq_len, vocab_size]
            mask_logits = logits[0, mask_pos]  # Shape: [vocab_size]
            
            # Step 2.4: Score each label using verbalizers
            label_scores = {}
            for label in self.label_list:
                verbalizer_ids = self.label_token_ids.get(label, [])
                if not verbalizer_ids:
                    label_scores[label] = float('-inf')
                else:
                    # Aggregate scores using log-sum-exp for numerical stability
                    scores = mask_logits[verbalizer_ids]
                    label_scores[label] = torch.logsumexp(scores, dim=0).item()
            
            # Step 2.5: Determine prediction and confidence
            prediction = max(label_scores.items(), key=lambda x: x[1])[0]
            
            # Compute confidence via softmax over label scores
            score_tensor = torch.tensor(list(label_scores.values()))
            probabilities = F.softmax(score_tensor, dim=0)
            confidence = probabilities.max().item()
            
            results.append({
                "text": text,
                "prediction": prediction,
                "scores": label_scores,
                "confidence": confidence
            })
        
        return results
    
    def save_predictions(self, results: List[Dict], output_path: str) -> None:
        """
        Save zero-shot predictions to a TSV file.
        
        Args:
            results: List of prediction dictionaries
            output_path: Path to output file
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("text\tprediction\tconfidence\tscores\n")
            for r in results:
                scores_str = str(r["scores"]).replace("\t", " ")
                f.write(f"{r['text']}\t{r['prediction']}\t{r['confidence']:.4f}\t{scores_str}\n")
        logger.info(f"Zero-shot predictions saved to: {output_path}")


# ==============================================================================
# STEP 3: MULTITASK MODEL ARCHITECTURE
# ==============================================================================
"""
PIPELINE STEP 3: Multitask Model Architecture

This step defines a custom model that combines:
1. Sequence Classification Head - for sentiment prediction
2. Masked Language Modeling Head - for auxiliary task

The multitask architecture helps in few-shot scenarios by:
- Regularizing the encoder through the MLM objective
- Preventing catastrophic forgetting of pretrained knowledge
- Improving generalization on small datasets (<2k samples)
"""


class MultitaskViSoBERTConfig(PretrainedConfig):
    """
    Configuration for the Multitask ViSoBERT model.
    """
    model_type = "multitask_visobert"
    
    def __init__(
        self,
        num_labels: int = 3,
        mlm_weight: float = 0.2,
        hidden_dropout_prob: float = 0.1,
        classifier_dropout: float = 0.1,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.num_labels = num_labels
        self.mlm_weight = mlm_weight
        self.hidden_dropout_prob = hidden_dropout_prob
        self.classifier_dropout = classifier_dropout


class MultitaskViSoBERT(PreTrainedModel):
    """
    Multitask ViSoBERT model for sentiment analysis with auxiliary MLM.
    
    Architecture:
        ┌─────────────────────────────────────────────┐
        │              XLM-R Encoder                  │
        │         (ViSoBERT pretrained)               │
        │              + LoRA Adapters                │
        └───────────────────┬─────────────────────────┘
                            │
            ┌───────────────┼───────────────┐
            │                               │
            ▼                               ▼
    ┌───────────────┐              ┌───────────────┐
    │  CLS Pooler   │              │  MLM Head     │
    │   + Dropout   │              │ (tied weights)│
    │   + Linear    │              └───────────────┘
    └───────────────┘                      │
            │                               │
            ▼                               ▼
    ┌───────────────┐              ┌───────────────┐
    │  Sentiment    │              │   MLM Loss    │
    │   Logits      │              │   (auxiliary) │
    └───────────────┘              └───────────────┘
    
    Loss = CrossEntropy(sentiment) + mlm_weight * CrossEntropy(MLM)
    """
    
    config_class = MultitaskViSoBERTConfig
    
    def __init__(self, config: MultitaskViSoBERTConfig, base_model_name: str):
        """
        Initialize the multitask model.
        
        Args:
            config: Model configuration
            base_model_name: HuggingFace model identifier for base encoder
        """
        super().__init__(config)
        
        self.num_labels = config.num_labels
        self.mlm_weight = config.mlm_weight
        
        # Step 3.1: Load shared XLM-R encoder (ViSoBERT)
        logger.info(f"Loading base encoder: {base_model_name}")
        self.encoder = XLMRobertaModel.from_pretrained(base_model_name)
        hidden_size = self.encoder.config.hidden_size
        
        # Step 3.2: Classification head
        self.classifier_dropout = nn.Dropout(config.classifier_dropout)
        self.classifier = nn.Linear(hidden_size, config.num_labels)
        
        # Step 3.3: MLM head (tied with input embeddings)
        self.lm_head = RobertaLMHead(self.encoder.config)
        # Tie decoder weights to word embeddings for parameter efficiency
        self.lm_head.decoder.weight = self.encoder.get_input_embeddings().weight
        
        # Step 3.4: Loss functions
        self.classification_loss = nn.CrossEntropyLoss()
        self.mlm_loss = nn.CrossEntropyLoss(ignore_index=-100)
        
        # Initialize weights
        self.post_init()
        logger.info(f"Multitask model initialized: {config.num_labels} labels, MLM weight: {config.mlm_weight}")
    
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        mlm_input_ids: Optional[torch.Tensor] = None,
        mlm_attention_mask: Optional[torch.Tensor] = None,
        mlm_labels: Optional[torch.Tensor] = None,
        return_dict: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for multitask learning.
        
        Args:
            input_ids: Input token IDs for classification
            attention_mask: Attention mask for classification
            labels: Classification labels
            mlm_input_ids: Masked input IDs for MLM
            mlm_attention_mask: Attention mask for MLM
            mlm_labels: MLM labels (-100 for non-masked tokens)
            return_dict: Whether to return dictionary
            
        Returns:
            Dictionary containing loss and logits
        """
        # Step 3.5: Encode input for classification
        encoder_outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        # Use CLS token representation for classification
        cls_output = encoder_outputs.last_hidden_state[:, 0, :]  # [batch, hidden]
        cls_output = self.classifier_dropout(cls_output)
        classification_logits = self.classifier(cls_output)  # [batch, num_labels]
        
        # Compute classification loss
        total_loss = None
        if labels is not None:
            cls_loss = self.classification_loss(classification_logits, labels)
            total_loss = cls_loss
        
        # Step 3.6: MLM auxiliary task (optional)
        if mlm_input_ids is not None and mlm_labels is not None:
            # Encode masked input
            mlm_outputs = self.encoder(
                input_ids=mlm_input_ids,
                attention_mask=mlm_attention_mask,
                return_dict=True
            )
            
            # Compute MLM predictions
            mlm_logits = self.lm_head(mlm_outputs.last_hidden_state)  # [batch, seq, vocab]
            
            # Compute MLM loss
            mlm_loss_value = self.mlm_loss(
                mlm_logits.view(-1, mlm_logits.size(-1)),
                mlm_labels.view(-1)
            )
            
            # Combine losses
            if total_loss is None:
                total_loss = self.mlm_weight * mlm_loss_value
            else:
                total_loss = total_loss + self.mlm_weight * mlm_loss_value
        
        return {
            "loss": total_loss,
            "logits": classification_logits,
        }
    
    def get_encoder(self):
        """Return the encoder for PEFT wrapping."""
        return self.encoder
    
    def set_encoder(self, encoder):
        """Set the encoder (used after PEFT wrapping)."""
        self.encoder = encoder


# ==============================================================================
# STEP 4: DATA PROCESSING AND COLLATION
# ==============================================================================
"""
PIPELINE STEP 4: Data Processing

This step handles:
- Loading and preprocessing datasets from CSV files
- Creating train/validation splits
- Building data collators for both classification and MLM tasks
- K-fold cross-validation setup
"""


@dataclass
class MultitaskDataCollator:
    """
    Data collator that creates batches for both classification and MLM tasks.
    
    For each batch, it produces:
    - Classification inputs (input_ids, attention_mask, labels)
    - MLM inputs (mlm_input_ids, mlm_attention_mask, mlm_labels) if enabled
    
    The MLM inputs are created by randomly masking tokens in the same texts,
    allowing the model to learn from both objectives simultaneously.
    """
    
    tokenizer: Any
    max_length: int = 192
    enable_mlm: bool = True
    mlm_probability: float = 0.15
    pad_to_multiple_of: Optional[int] = None
    
    def __post_init__(self):
        """Initialize internal collators."""
        self.padding_collator = DataCollatorWithPadding(
            tokenizer=self.tokenizer,
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of
        )
        
        if self.enable_mlm:
            self.mlm_collator = DataCollatorForLanguageModeling(
                tokenizer=self.tokenizer,
                mlm=True,
                mlm_probability=self.mlm_probability
            )
    
    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        """
        Collate a batch of features.
        
        Args:
            features: List of feature dictionaries with 'text' and 'labels' keys
            
        Returns:
            Batch dictionary with all required tensors
        """
        # Step 4.1: Extract texts and labels
        texts = [f["text"] for f in features]
        labels = [f["labels"] for f in features]
        
        # Step 4.2: Tokenize for classification
        encodings = self.tokenizer(
            texts,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt"
        )
        
        batch = {
            "input_ids": encodings["input_ids"],
            "attention_mask": encodings["attention_mask"],
            "labels": torch.tensor(labels, dtype=torch.long)
        }
        
        # Step 4.3: Create MLM batch if enabled
        if self.enable_mlm:
            # Tokenize again for MLM (we'll mask these)
            mlm_encodings = self.tokenizer(
                texts,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
                padding=True
            )
            
            # Apply MLM masking
            mlm_batch = self.mlm_collator([
                {"input_ids": ids} for ids in mlm_encodings["input_ids"]
            ])
            
            batch["mlm_input_ids"] = mlm_batch["input_ids"]
            batch["mlm_attention_mask"] = mlm_encodings["attention_mask"]
            batch["mlm_labels"] = mlm_batch["labels"]
        
        return batch


def load_dataset_from_csv(
    train_csv: str,
    val_csv: Optional[str],
    label_list: List[str],
    test_size: float = 0.1,
    seed: int = 42
) -> DatasetDict:
    """
    Load and preprocess datasets from CSV files.
    
    Expected CSV format:
        text,label
        "Sample text here","positive"
        ...
    
    Args:
        train_csv: Path to training CSV
        val_csv: Path to validation CSV (optional)
        label_list: List of valid labels
        test_size: Validation split ratio if val_csv not provided
        seed: Random seed for splitting
        
    Returns:
        DatasetDict with 'train' and 'validation' splits
    """
    logger.info(f"Loading training data from: {train_csv}")
    
    # Step 4.4: Load CSV files
    train_dataset = load_dataset("csv", data_files=train_csv)["train"]
    
    if val_csv:
        logger.info(f"Loading validation data from: {val_csv}")
        val_dataset = load_dataset("csv", data_files=val_csv)["train"]
    else:
        logger.info(f"No validation file provided, splitting train data ({test_size*100:.0f}% for validation)")
        split = train_dataset.train_test_split(test_size=test_size, seed=seed)
        train_dataset = split["train"]
        val_dataset = split["test"]
    
    # Step 4.5: Map label strings to integers
    label2id = {label: idx for idx, label in enumerate(label_list)}
    
    def preprocess_example(example):
        """Convert label string to integer ID."""
        label_str = str(example["label"]).strip().lower()
        return {
            "text": str(example["text"]),
            "labels": label2id.get(label_str, -1)
        }
    
    # Apply preprocessing
    train_dataset = train_dataset.map(
        preprocess_example,
        remove_columns=train_dataset.column_names
    )
    val_dataset = val_dataset.map(
        preprocess_example,
        remove_columns=val_dataset.column_names
    )
    
    # Filter out invalid labels
    train_dataset = train_dataset.filter(lambda x: x["labels"] >= 0)
    val_dataset = val_dataset.filter(lambda x: x["labels"] >= 0)
    
    logger.info(f"Training samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")
    
    return DatasetDict({
        "train": train_dataset,
        "validation": val_dataset
    })


def create_kfold_splits(
    dataset: Dataset,
    n_folds: int,
    seed: int = 42
) -> List[Tuple[Dataset, Dataset]]:
    """
    Create K-fold cross-validation splits.
    
    Args:
        dataset: Full dataset to split
        n_folds: Number of folds
        seed: Random seed
        
    Returns:
        List of (train_dataset, val_dataset) tuples
    """
    logger.info(f"Creating {n_folds}-fold cross-validation splits")
    
    # Convert to pandas for sklearn compatibility
    df = dataset.to_pandas()
    texts = df["text"].values
    labels = df["labels"].values
    
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    
    splits = []
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(texts, labels)):
        train_df = df.iloc[train_idx][["text", "labels"]]
        val_df = df.iloc[val_idx][["text", "labels"]]
        
        train_ds = Dataset.from_pandas(train_df, preserve_index=False)
        val_ds = Dataset.from_pandas(val_df, preserve_index=False)
        
        splits.append((train_ds, val_ds))
        logger.info(f"Fold {fold_idx + 1}: Train={len(train_ds)}, Val={len(val_ds)}")
    
    return splits


# ==============================================================================
# STEP 5: TRAINING AND EVALUATION
# ==============================================================================
"""
PIPELINE STEP 5: Training and Evaluation

This step implements:
- Few-shot fine-tuning with LoRA adapters
- Multitask training with combined loss
- Evaluation metrics computation
- Model checkpointing and early stopping
"""


def compute_metrics(eval_pred) -> Dict[str, float]:
    """
    Compute evaluation metrics for sentiment classification.
    
    Args:
        eval_pred: EvalPrediction containing predictions and labels
        
    Returns:
        Dictionary of computed metrics
    """
    predictions = eval_pred.predictions
    labels = eval_pred.label_ids
    
    # Get predicted class indices
    preds = np.argmax(predictions, axis=1)
    
    # Compute metrics
    accuracy = accuracy_score(labels, preds)
    f1_macro = f1_score(labels, preds, average="macro")
    f1_weighted = f1_score(labels, preds, average="weighted")
    precision = precision_score(labels, preds, average="macro", zero_division=0)
    recall = recall_score(labels, preds, average="macro", zero_division=0)
    
    return {
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "precision": precision,
        "recall": recall,
    }


class FewShotTrainer:
    """
    Trainer for few-shot sentiment classification with multitask learning.
    
    This trainer:
    1. Initializes the MultitaskViSoBERT model
    2. Applies LoRA adapters for parameter-efficient fine-tuning
    3. Trains with combined classification + MLM loss
    4. Supports K-fold cross-validation for robust evaluation
    """
    
    def __init__(self, config: PipelineConfig):
        """
        Initialize the trainer.
        
        Args:
            config: Pipeline configuration
        """
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Initialize tokenizer
        logger.info(f"Loading tokenizer: {config.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name, use_fast=True)
        
        # Label mappings
        self.label2id = {label: idx for idx, label in enumerate(config.label_list)}
        self.id2label = {idx: label for idx, label in enumerate(config.label_list)}
    
    def _create_model(self) -> MultitaskViSoBERT:
        """
        Create and configure the multitask model with LoRA.
        
        Returns:
            Configured MultitaskViSoBERT model
        """
        # Step 5.1: Create model configuration
        model_config = MultitaskViSoBERTConfig(
            num_labels=len(self.config.label_list),
            mlm_weight=self.config.mlm_weight,
        )
        
        # Step 5.2: Initialize model
        model = MultitaskViSoBERT(model_config, self.config.model_name)
        
        # Step 5.3: Apply LoRA adapters to encoder
        lora_config = LoraConfig(
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            task_type=TaskType.SEQ_CLS,
            target_modules=["query", "key", "value"],  # Attention projections
            bias="none",
        )
        
        # Wrap encoder with LoRA
        model.encoder = get_peft_model(model.encoder, lora_config)
        
        # Log trainable parameters
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        logger.info(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100 * trainable_params / total_params:.2f}%)")
        
        return model
    
    def _create_training_args(self, output_dir: str) -> TrainingArguments:
        """
        Create training arguments.
        
        Args:
            output_dir: Directory for outputs and checkpoints
            
        Returns:
            TrainingArguments instance
        """
        return TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=self.config.epochs,
            per_device_train_batch_size=self.config.batch_size,
            per_device_eval_batch_size=self.config.batch_size,
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            warmup_ratio=self.config.warmup_ratio,
            
            # Evaluation settings
            eval_strategy="steps",
            eval_steps=50,
            save_strategy="steps",
            save_steps=50,
            
            # Best model selection
            load_best_model_at_end=True,
            metric_for_best_model="f1_macro",
            greater_is_better=True,
            
            # Logging
            logging_dir=os.path.join(output_dir, "logs"),
            logging_steps=20,
            report_to="none",
            
            # Reproducibility
            seed=self.config.seed,
            data_seed=self.config.seed,
            
            # Efficiency
            fp16=torch.cuda.is_available(),
            dataloader_num_workers=2,
            
            # Save limits
            save_total_limit=2,
        )
    
    def train_single_split(
        self,
        train_dataset: Dataset,
        val_dataset: Dataset,
        fold_name: str = ""
    ) -> Dict[str, float]:
        """
        Train on a single train/validation split.
        
        Args:
            train_dataset: Training dataset
            val_dataset: Validation dataset
            fold_name: Name suffix for this fold (for k-fold CV)
            
        Returns:
            Dictionary of evaluation metrics
        """
        output_dir = os.path.join(self.config.output_dir, f"run{fold_name}")
        os.makedirs(output_dir, exist_ok=True)
        
        # Step 5.4: Create model
        model = self._create_model()
        
        # Step 5.5: Create data collator
        data_collator = MultitaskDataCollator(
            tokenizer=self.tokenizer,
            max_length=self.config.max_length,
            enable_mlm=self.config.multitask_mlm,
            mlm_probability=0.15
        )
        
        # Step 5.6: Create training arguments
        training_args = self._create_training_args(output_dir)
        
        # Step 5.7: Initialize trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            tokenizer=self.tokenizer,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
            callbacks=[
                EarlyStoppingCallback(early_stopping_patience=self.config.patience)
            ],
        )
        
        # Step 5.8: Train
        logger.info(f"Starting training{fold_name}...")
        trainer.train()
        
        # Step 5.9: Evaluate
        logger.info("Evaluating model...")
        eval_results = trainer.evaluate()
        
        # Step 5.10: Save model
        trainer.save_model(os.path.join(output_dir, "best_model"))
        self.tokenizer.save_pretrained(os.path.join(output_dir, "best_model"))
        
        # Log results
        logger.info(f"Evaluation results{fold_name}:")
        for metric, value in eval_results.items():
            logger.info(f"  {metric}: {value:.4f}")
        
        return eval_results
    
    def train_with_kfold(
        self,
        dataset: Dataset
    ) -> Dict[str, float]:
        """
        Train with K-fold cross-validation.
        
        Args:
            dataset: Full dataset for cross-validation
            
        Returns:
            Dictionary of aggregated metrics (mean and std)
        """
        # Create K-fold splits
        splits = create_kfold_splits(
            dataset,
            n_folds=self.config.k_folds,
            seed=self.config.seed
        )
        
        # Train on each fold
        all_results = []
        for fold_idx, (train_ds, val_ds) in enumerate(splits):
            logger.info(f"\n{'='*60}")
            logger.info(f"Training Fold {fold_idx + 1}/{self.config.k_folds}")
            logger.info(f"{'='*60}\n")
            
            results = self.train_single_split(
                train_ds,
                val_ds,
                fold_name=f"_fold{fold_idx + 1}"
            )
            all_results.append(results)
        
        # Aggregate results
        aggregated = {}
        metric_keys = all_results[0].keys()
        
        for metric in metric_keys:
            values = [r[metric] for r in all_results]
            aggregated[f"{metric}_mean"] = np.mean(values)
            aggregated[f"{metric}_std"] = np.std(values)
        
        # Log aggregated results
        logger.info(f"\n{'='*60}")
        logger.info("K-Fold Cross-Validation Results:")
        logger.info(f"{'='*60}")
        for metric in ["eval_accuracy", "eval_f1_macro", "eval_f1_weighted"]:
            if f"{metric}_mean" in aggregated:
                mean = aggregated[f"{metric}_mean"]
                std = aggregated[f"{metric}_std"]
                logger.info(f"  {metric}: {mean:.4f} ± {std:.4f}")
        
        return aggregated


# ==============================================================================
# STEP 6: MAIN PIPELINE EXECUTION
# ==============================================================================
"""
PIPELINE STEP 6: Main Execution

This step orchestrates the entire pipeline:
1. Parse arguments and initialize configuration
2. Set random seeds for reproducibility
3. Execute zero-shot OR few-shot training based on mode
4. Save results and model artifacts
"""


def run_zero_shot_pipeline(args: argparse.Namespace) -> None:
    """
    Execute zero-shot sentiment classification pipeline.
    
    Args:
        args: Parsed command-line arguments
    """
    logger.info("="*60)
    logger.info("ZERO-SHOT SENTIMENT CLASSIFICATION PIPELINE")
    logger.info("="*60)
    
    # Validate inputs
    if not args.texts_file:
        raise ValueError("--texts_file is required for zero-shot mode")
    
    if not os.path.exists(args.texts_file):
        raise FileNotFoundError(f"Texts file not found: {args.texts_file}")
    
    # Step 6.1: Initialize classifier
    classifier = ZeroShotClassifier(
        model_name=args.model_name,
        label_list=args.label_list,
        verbalizers=LABEL_VERBALIZERS,
        max_length=args.max_length
    )
    
    # Step 6.2: Load texts
    logger.info(f"Loading texts from: {args.texts_file}")
    with open(args.texts_file, "r", encoding="utf-8") as f:
        texts = [line.strip() for line in f if line.strip()]
    logger.info(f"Loaded {len(texts)} texts for classification")
    
    # Step 6.3: Perform classification
    logger.info("Performing zero-shot classification...")
    results = classifier.predict(texts)
    
    # Step 6.4: Save results
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, "zero_shot_predictions.tsv")
    classifier.save_predictions(results, output_path)
    
    # Step 6.5: Print summary
    logger.info("\nClassification Summary:")
    label_counts = {}
    for r in results:
        label = r["prediction"]
        label_counts[label] = label_counts.get(label, 0) + 1
    
    for label, count in sorted(label_counts.items()):
        percentage = 100 * count / len(results)
        logger.info(f"  {label}: {count} ({percentage:.1f}%)")
    
    logger.info(f"\nZero-shot pipeline completed successfully!")


def run_few_shot_pipeline(args: argparse.Namespace) -> None:
    """
    Execute few-shot fine-tuning pipeline.
    
    Args:
        args: Parsed command-line arguments
    """
    logger.info("="*60)
    logger.info("FEW-SHOT FINE-TUNING PIPELINE")
    logger.info("="*60)
    
    # Validate inputs
    if not args.train_csv:
        raise ValueError("--train_csv is required for few-shot mode")
    
    if not os.path.exists(args.train_csv):
        raise FileNotFoundError(f"Training file not found: {args.train_csv}")
    
    # Step 6.6: Create configuration
    config = PipelineConfig(
        model_name=args.model_name,
        label_list=args.label_list,
        max_length=args.max_length,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        multitask_mlm=args.multitask_mlm,
        mlm_weight=args.mlm_weight,
        k_folds=args.k_folds,
        patience=args.patience,
        output_dir=args.output_dir
    )
    
    # Step 6.7: Initialize trainer
    trainer = FewShotTrainer(config)
    
    # Step 6.8: Load dataset
    datasets = load_dataset_from_csv(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        label_list=args.label_list,
        seed=args.seed
    )
    
    # Step 6.9: Train
    if config.k_folds > 1:
        # K-fold cross-validation
        logger.info(f"Running {config.k_folds}-fold cross-validation")
        results = trainer.train_with_kfold(datasets["train"])
    else:
        # Single split training
        results = trainer.train_single_split(
            datasets["train"],
            datasets["validation"]
        )
    
    logger.info(f"\nFew-shot pipeline completed successfully!")
    logger.info(f"Model saved to: {config.output_dir}")


def main():
    """
    Main entry point for the pipeline.
    """
    # Parse arguments
    args = parse_arguments()
    
    # Set seeds for reproducibility
    set_all_seeds(args.seed)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Execute pipeline based on mode
    if args.mode == "zero-shot":
        run_zero_shot_pipeline(args)
    elif args.mode == "few-shot":
        run_few_shot_pipeline(args)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PubMedBERT - Training Script (Benchmark Version)

This script loads 'complete_dataset.xlsx',
excludes items present in 'benchmark.xlsx' from training/validation,
uses 'benchmark.xlsx' as test set,
trains a PubMedBERT model, and saves the results.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoModel, AutoTokenizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc, ndcg_score
import pandas as pd
import numpy as np
from tqdm import tqdm
import pickle
import os
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import torch.nn.functional as F

# === CONFIG ===
MODEL_NAME = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract"
MAX_LENGTH = 512
BATCH_SIZE = 4
EPOCHS = 2
LEARNING_RATE = 2e-5
DATASET_FILE = "complete_dataset.xlsx" # Main data
BENCHMARK_FILE = "benchmark.xlsx"       # Test set to exclude from train/val
MODEL_DIR = "pubmedbert_classifier"   # Output directory

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# === DATASET CLASS ===
class BiomedDataset(Dataset):
    # Convert text to numbers that BERT understands
    # Combine: "TITLE [SEP] ABSTRACT"
    # Return: input_ids, attention_mask, labels
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }

# === MODEL CLASS ===
class PubMedBERTClassifier(nn.Module):
    # BERT: 110 million pre-trained parameters
    # Dropout: 30% neurons off (prevents overfitting)
    # Classifier: 2 outputs (Relevant/Non-Relevant)

    def __init__(self, model_name, n_classes=2):
        super(PubMedBERTClassifier, self).__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(self.bert.config.hidden_size, n_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output
        output = self.dropout(pooled_output)
        return self.classifier(output)

# === NEW HELPER FUNCTION (for benchmark 0/1) ===
def _load_data_from_df(df):
    """Helper function to extract texts, labels and unique keys from a DataFrame.
    This version handles 0/1 labels for the BENCHMARK.
    """
    texts = []
    labels = []
    keys = set()

    for _, row in df.iterrows():
        title = str(row.get('title', ''))
        abstract = str(row.get('abstract', ''))
        combined_text = f"{title} [SEP] {abstract}"

        # Avoid duplicates (if present in the same file)
        if combined_text in keys:
            continue
        keys.add(combined_text)

        texts.append(combined_text)

        # --- BENCHMARK HANDLING (0/1) ---
        try:
            # Read directly 0 or 1
            label = int(row['label'])
        except ValueError:
            # Fallback if it's not a number (e.g. '0.0' or empty text)
            try:
                label = int(float(row['label']))
            except (ValueError, TypeError):
                label = 0 # Default to Non-Relevant if value is invalid

        labels.append(label)

    return texts, labels, keys

# === DATA LOADING FUNCTION (MODIFIED to handle both formats) ===
def load_and_prepare_data(main_filepath: str, benchmark_filepath: str):
    """Load the main dataset and benchmark.
    Returns:
    - (texts_pool, labels_pool): Data from main_filepath *excluding* those in benchmark.
    - (texts_benchmark, labels_benchmark): Data from benchmark_filepath (for testing).
    """
    print(f"\nPHASE 1: Loading data...")
    print(f"   - Benchmark (Test Set): {benchmark_filepath} (format 0/1)")

    try:
        df_benchmark = pd.read_excel(benchmark_filepath)
        # 1. LOAD BENCHMARK (use 0/1 logic)
        texts_benchmark, labels_benchmark, benchmark_keys = _load_data_from_df(df_benchmark)
        print(f"   - Loaded {len(texts_benchmark)} benchmark items (Test Set).")
    except FileNotFoundError:
        print(f"Error: Benchmark file {benchmark_filepath} not found.")
        return None, None
    except Exception as e:
        print(f"Error loading benchmark file {benchmark_filepath}: {e}")
        return None, None

    print(f"   - Main dataset: {main_filepath} (format relevant/non_relevant)")
    try:
        df_main = pd.read_excel(main_filepath)
    except FileNotFoundError:
        print(f"Error: Main dataset {main_filepath} not found.")
        print("Make sure to run 'create_dataset.py' first.")
        return None, None
    except Exception as e:
        print(f"Error loading main dataset file {main_filepath}: {e}")
        return None, None

    # 2. LOAD MAIN DATASET (use relevant/non_relevant logic)
    texts_pool = []
    labels_pool = []
    excluded_count = 0

    for _, row in df_main.iterrows():
        title = str(row.get('title', ''))
        abstract = str(row.get('abstract', ''))
        combined_text = f"{title} [SEP] {abstract}"

        # Check if this item is in the benchmark set
        if combined_text in benchmark_keys:
            excluded_count += 1
            continue  # Skip this item, it won't be used for train/val

        # If not in benchmark, add it to the pool for train/val
        texts_pool.append(combined_text)

        # --- MAIN DATASET HANDLING (relevant/non_relevant) ---
        label = 1 if str(row['label']).lower() == 'relevant' else 0
        labels_pool.append(label)

    print(f"Data for Training/Validation loaded: {len(texts_pool)} samples.")
    print(f"   ({excluded_count} items from main file were excluded as they are in the benchmark set)")

    # Return the two separate data sets
    return (texts_pool, labels_pool), (texts_benchmark, labels_benchmark)

# === DATA SPLIT FUNCTION (MODIFIED) ===
def create_train_val_splits(texts_pool, labels_pool):
    """Create splits for training/validation from filtered data pool."""
    print("\nPHASE 2: Creating data splits (Train/Val only)...")

    # The data pool (texts_pool) is equivalent to the old 'texts_train_val'.
    # We use the same split proportion (0.176 for validation)
    # to maintain the original division (~70% train / 15% val).

    texts_train, texts_val, labels_train, labels_val = train_test_split(
        texts_pool, labels_pool, test_size=0.176, random_state=42, stratify=labels_pool
    )

    print(f"Dataset splits (from non-benchmark data):")
    print(f"   - Training: {len(texts_train)} samples")
    print(f"   - Validation: {len(texts_val)} samples")

    return (texts_train, texts_val), (labels_train, labels_val)

# === TRAINING FUNCTION (UNCHANGED) ===
def train_model(texts_train, texts_val, labels_train, labels_val, tokenizer):
    """Train the PubMedBERT model"""
    print("\nPHASE 4: Training model...")

    train_dataset = BiomedDataset(texts_train, labels_train, tokenizer, MAX_LENGTH)
    val_dataset = BiomedDataset(texts_val, labels_val, tokenizer, MAX_LENGTH)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = PubMedBERTClassifier(MODEL_NAME).to(device)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(EPOCHS):
        print(f"Epoch {epoch+1}/{EPOCHS}")

        total_loss = 0
        correct_predictions = 0
        total_predictions = 0

        for batch in tqdm(train_loader, desc="Training"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            optimizer.zero_grad()

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            predictions = torch.argmax(outputs, dim=1)
            correct_predictions += (predictions == labels).sum().item()
            total_predictions += labels.size(0)

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                predictions = torch.argmax(outputs, dim=1)

                val_correct += (predictions == labels).sum().item()
                val_total += labels.size(0)

        avg_loss = total_loss / len(train_loader)
        train_accuracy = correct_predictions / total_predictions
        val_accuracy = val_correct / val_total

        print(f"  Epoch {epoch+1} - Loss: {avg_loss:.4f}, Train Acc: {train_accuracy:.4f}, Val Acc: {val_accuracy:.4f}")

        model.train()

    return model

# === RANKING METRICS FUNCTIONS ===
def calculate_average_precision(y_true, y_scores):
    """Calculate Average Precision (AP) for a single query"""
    # Sort by scores in descending order
    sorted_indices = np.argsort(y_scores)[::-1]
    y_true_sorted = y_true[sorted_indices]

    # Calculate precision at each relevant document
    precisions = []
    num_relevant = 0

    for i, label in enumerate(y_true_sorted):
        if label == 1:  # Relevant document
            num_relevant += 1
            precision = num_relevant / (i + 1)
            precisions.append(precision)

    if len(precisions) == 0:
        return 0.0

    return np.mean(precisions)

def calculate_map(y_true, y_scores):
    """Calculate Mean Average Precision (MAP)"""
    # For binary classification, we treat the entire test set as one query
    return calculate_average_precision(y_true, y_scores)

def calculate_mpr(y_true, y_scores):
    """Calculate Mean Precision at R (MPR) - R is the number of relevant docs"""
    sorted_indices = np.argsort(y_scores)[::-1]
    y_true_sorted = y_true[sorted_indices]

    num_relevant = np.sum(y_true)
    if num_relevant == 0:
        return 0.0

    # Precision at R (number of relevant documents)
    precision_at_r = np.sum(y_true_sorted[:num_relevant]) / num_relevant
    return precision_at_r

def calculate_ndcg_at_k(y_true, y_scores, k=None):
    """Calculate Normalized Discounted Cumulative Gain at k"""
    if k is None:
        k = len(y_true)

    # Sort by scores in descending order
    sorted_indices = np.argsort(y_scores)[::-1]
    y_true_sorted = y_true[sorted_indices]

    # Calculate DCG@k
    dcg = 0.0
    for i in range(min(k, len(y_true_sorted))):
        dcg += y_true_sorted[i] / np.log2(i + 2)  # i+2 because log2(1) = 0

    # Calculate IDCG@k (Ideal DCG)
    y_true_ideal = np.sort(y_true)[::-1]  # Sort in descending order
    idcg = 0.0
    for i in range(min(k, len(y_true_ideal))):
        idcg += y_true_ideal[i] / np.log2(i + 2)

    if idcg == 0:
        return 0.0

    return dcg / idcg

def calculate_ranking_metrics(y_true, y_scores):
    """Calculate all ranking metrics"""
    y_true = np.array(y_true)
    y_scores = np.array(y_scores)

    map_score = calculate_map(y_true, y_scores)
    mpr_score = calculate_mpr(y_true, y_scores)
    ndcg_10 = calculate_ndcg_at_k(y_true, y_scores, k=10)
    ndcg_all = calculate_ndcg_at_k(y_true, y_scores, k=None)

    return {
        'MAP': map_score,
        'MPR': mpr_score,
        'NDCG@10': ndcg_10,
        'NDCG': ndcg_all
    }

# === EVALUATION FUNCTION ===
def evaluate_model(model, texts_test, labels_test, tokenizer, model_dir):
    """Evaluate the model on test set and generate plots"""
    print("\nPHASE 5: Evaluating model on Test Set (Benchmark)...")

    test_dataset = BiomedDataset(texts_test, labels_test, tokenizer, MAX_LENGTH)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model.eval()
    predictions = []
    true_labels = []
    all_probs = [] # For ROC curve

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

            # Calculate probabilities for positive class (for ROC)
            # Apply Softmax to logits
            probs = F.softmax(outputs, dim=1)
            all_probs.extend(probs[:, 1].cpu().numpy()) # Probabilities for class '1' (relevant)

            # Calculate predictions (for accuracy and confusion matrix)
            batch_predictions = torch.argmax(outputs, dim=1)

            predictions.extend(batch_predictions.cpu().numpy())

            true_labels.extend(labels.cpu().numpy())

    # Calculate metrics
    accuracy = accuracy_score(true_labels, predictions)
    print(f"\nFinal Test Accuracy: {accuracy:.4f}")

    # Calculate ranking metrics
    ranking_metrics = calculate_ranking_metrics(true_labels, all_probs)
    print("\nRanking-based Metrics:")
    print(f"   MAP (Mean Average Precision): {ranking_metrics['MAP']:.4f}")
    print(f"   MPR (Mean Precision at R): {ranking_metrics['MPR']:.4f}")
    print(f"   NDCG@10: {ranking_metrics['NDCG@10']:.4f}")
    print(f"   NDCG (full): {ranking_metrics['NDCG']:.4f}")

    class_names = ['Non-Relevant', 'Relevant']
    report = classification_report(true_labels, predictions, target_names=class_names)
    print(f"\nClassification Report (on Benchmark):")
    print(report)

    cm = confusion_matrix(true_labels, predictions)
    print(f"\nConfusion Matrix (on Benchmark) (raw):")
    print(cm)

    # --- Plot Confusion Matrix ---
    print("\nGenerating Confusion Matrix plot...")
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix (on Benchmark Test Set)')
    cm_path = os.path.join(model_dir, "confusion_matrix_BENCHMARK.png") # Modified filename
    try:
        plt.savefig(cm_path)
        print(f"Confusion Matrix saved to {cm_path}")
    except Exception as e:
        print(f"Error saving confusion matrix: {e}")
    plt.close() # Close plot to free memory

    # --- Plot ROC Curve ---
    print("Generating ROC Curve plot...")
    fpr, tpr, thresholds = roc_curve(true_labels, all_probs)
    roc_auc = auc(fpr, tpr)
    print(f"Test AUC (on Benchmark): {roc_auc:.4f}")

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve (on Benchmark)')
    plt.legend(loc="lower right")
    roc_path = os.path.join(model_dir, "roc_curve_BENCHMARK.png") # Modified filename
    try:
        plt.savefig(roc_path)
        print(f"ROC Curve saved to {roc_path}")
    except Exception as e:
        print(f"Error saving ROC curve: {e}")
    plt.close() # Close plot

    return accuracy, report, cm, roc_auc, ranking_metrics

# === SAVE FUNCTION ===
def save_model(model, tokenizer, accuracy, report, roc_auc, ranking_metrics, model_dir):
    """Save the trained model and training info"""
    print("\nPHASE 6: Saving model...")

    # Directory is already created in main
    torch.save(model.state_dict(), os.path.join(model_dir, "model.pth"))
    tokenizer.save_pretrained(model_dir)

    training_info = {
        'model_name': MODEL_NAME,
        'max_length': MAX_LENGTH,
        'batch_size': BATCH_SIZE,
        'epochs': EPOCHS,
        'learning_rate': LEARNING_RATE,
        'test_accuracy_benchmark': accuracy, # Modified key
        'test_auc_benchmark': roc_auc,      # Modified key
        'ranking_metrics': ranking_metrics,  # Added ranking metrics
        'classification_report_benchmark': report, # Modified key
        'timestamp': datetime.now().isoformat()
    }

    with open(os.path.join(model_dir, "training_info.pkl"), "wb") as f:
        pickle.dump(training_info, f)

    print(f"Model and info saved to {model_dir}/")


# === MAIN FUNCTION (MODIFIED) ===
def main():
    """Main function for ML model training"""
    print("PubMedBERT Model Training (Benchmark Mode)")
    print("=" * 60)
    print(f"Using device: {device}")

    # Create output directory
    os.makedirs(MODEL_DIR, exist_ok=True)
    print(f"Model and results will be saved to: {MODEL_DIR}")

    # Data loading and preparation (MODIFIED)
    # Now load both files and separate train/val pool from test set
    data_tuple = load_and_prepare_data(DATASET_FILE, BENCHMARK_FILE)
    if data_tuple is None:
        return

    (texts_pool, labels_pool), (texts_test, labels_test) = data_tuple
    print(f"   - Test Set (Benchmark): {len(texts_test)} samples")


    # Data splits (MODIFIED)
    # Create train and val only from 'pool' (non-benchmark data)
    (texts_train, texts_val), (labels_train, labels_val) = create_train_val_splits(texts_pool, labels_pool)

    # Tokenizer preparation
    print("\nPHASE 3: Loading PubMedBERT tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Training
    # Train only on train/val (which don't contain benchmark data)
    model = train_model(texts_train, texts_val, labels_train, labels_val, tokenizer)

    # Evaluation
    # Pass MODEL_DIR to save plots
    accuracy, report, cm, roc_auc, ranking_metrics = evaluate_model(model, texts_test, labels_test, tokenizer, MODEL_DIR)

    # Save model
    # Pass new values and MODEL_DIR
    save_model(model, tokenizer, accuracy, report, roc_auc, ranking_metrics, MODEL_DIR)

    print(f"\nPubMedBERT system training completed!")
    print(f"   Final accuracy (on Benchmark): {accuracy:.4f}")
    print(f"   Final AUC (on Benchmark): {roc_auc:.4f}")
    print(f"   Ranking Metrics - MAP: {ranking_metrics['MAP']:.4f}, MPR: {ranking_metrics['MPR']:.4f}, NDCG: {ranking_metrics['NDCG']:.4f}")
    print(f"   Model saved to '{MODEL_DIR}/'")
    print(f"   Plots saved: 'confusion_matrix_BENCHMARK.png', 'roc_curve_BENCHMARK.png'")

if __name__ == "__main__":
    main()
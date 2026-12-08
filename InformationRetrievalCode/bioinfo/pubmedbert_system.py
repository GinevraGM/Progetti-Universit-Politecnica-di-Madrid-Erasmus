import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoModel, AutoTokenizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pandas as pd
import numpy as np
from tqdm import tqdm
import pickle
import os
import requests
import time
import re
from typing import Optional, List, Dict
from datetime import datetime

# === CONFIG ===
MODEL_NAME = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract"     #PubMedBERT
MAX_LENGTH = 512
BATCH_SIZE = 4
EPOCHS = 2
LEARNING_RATE = 2e-5
N_RESULTS = 650
NON_RELEVANT_TOPIC = "cancer genomics"

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# === DATA COLLECTION CLASS ===
class PubMedDataCollector:
    # Class for collecting data from PubMed API
    # - get_abstract_by_title() - Search abstract by title
    # - get_relevant_dataset() - Load from your Excel file
    # - get_non_relevant_dataset() - Download non-relevant documents
    # - create_complete_dataset() - Combine everything
    
    def __init__(self, delay: float = 0.5):
        self.delay = delay
        self.esearch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        self.efetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    
    def get_abstract_by_title(self, title: str) -> Optional[str]:
        """Search for an article by title and return the abstract"""
        search_strategies = [
            f'"{title}"[Title]',
            f'"{title}"',
            title
        ]
        
        for strategy in search_strategies:
            params = {
                "db": "pubmed",
                "term": strategy,
                "retmode": "json"
            }

            try:
                search_response = requests.get(self.esearch_url, params=params, timeout=10)
                data = search_response.json()
                idlist = data.get("esearchresult", {}).get("idlist", [])
                
                if idlist:
                    break
                    
            except Exception as e:
                print(f"Error in search: {e}")
                continue
        
        if not idlist:
            return None

        pmid = idlist[0]

        params = {
            "db": "pubmed",
            "id": pmid,
            "retmode": "xml",
            "rettype": "abstract"
        }

        try:
            fetch_response = requests.get(self.efetch_url, params=params, timeout=10)
            xml_content = fetch_response.text
            
            abstract = self._extract_abstract_from_xml(xml_content)
            time.sleep(self.delay)
            return abstract
            
        except Exception as e:
            print(f"Error retrieving abstract: {e}")
            return None

    # RELEVANT: excel -> title -> esearch pubmed -> pmid -> efetch pubmed -> abstract
    
    def _extract_abstract_from_xml(self, xml_content: str) -> str:
        """Extract abstract from PubMed XML content"""
        abstract = ""
        if "<AbstractText" in xml_content:
            abstract_matches = re.findall(
                r'<AbstractText[^>]*>(.*?)</AbstractText>', 
                xml_content, 
                re.DOTALL
            )
            if abstract_matches:
                abstract = " ".join([
                    match.strip() for match in abstract_matches 
                    if match.strip()
                ])
        return abstract
    
    def get_relevant_dataset(self, excel_file: str = "publications.xlsx", max_results: int = 50) -> List[Dict[str, str]]:
        """Load relevant dataset from Excel file and retrieve abstracts"""
        print("PHASE 1: Collecting relevant documents...")
        
        try:
            df = pd.read_excel(excel_file)
        except FileNotFoundError:
            print(f"File {excel_file} not found!")
            return []
        
        relevant_data = []
        
        for index, row in df.iterrows():
            if len(relevant_data) >= max_results:
                break
                
            title = str(row.get('title', '')).strip()
            if not title or title.lower() == 'nan':
                continue
                
            print(f"Processing {index+1}: {title[:50]}...")
            
            abstract = self.get_abstract_by_title(title)
            
            if abstract:
                relevant_data.append({
                    'title': title,
                    'abstract': abstract,
                    'label': 'relevant'
                })
            else:
                print(f"   Abstract not found for: {title}")
        
        print(f"Collected {len(relevant_data)} relevant documents")
        return relevant_data
    
    def get_non_relevant_dataset(self, topic: str = "cancer genomics", n_results: int = 50) -> List[Dict[str, str]]:
        """Collect non-relevant documents on a specific topic"""
        print("PHASE 2: Collecting non-relevant documents...")
        
        # Build query that excludes relevant terms and searches in title
        excluded_terms = "polyphenol OR antioxidant OR phenolic OR flavonoid"
        search_query = f'("{topic}"[Title]) NOT ({excluded_terms})'
        
        params = {
            "db": "pubmed",
            "term": search_query,
            "retmax": n_results * 2,
            "retmode": "json"
        }
        
        try:
            search_response = requests.get(self.esearch_url, params=params, timeout=15)
            data = search_response.json()
            idlist = data.get("esearchresult", {}).get("idlist", [])
        except Exception as e:
            print(f"Error in search: {e}")
            return []
        
        if not idlist:
            print(f"No results found for: {topic}")
            return []
        
        non_relevant_data = []
        processed = 0
        
        for pmid in idlist:
            if len(non_relevant_data) >= n_results:
                break
                
            processed += 1
            print(f"Processing non-relevant {processed}: PMID {pmid}")
            
            title, abstract = self._get_title_and_abstract_by_pmid(pmid)
            
            if abstract and len(abstract.strip()) > 50:
                non_relevant_data.append({
                    'title': title or f"Article PMID {pmid}",
                    'abstract': abstract,
                    'label': 'non_relevant'
                })
            
            time.sleep(self.delay)
        
        print(f"Collected {len(non_relevant_data)} non-relevant documents")
        return non_relevant_data
    
    def _get_title_and_abstract_by_pmid(self, pmid: str) -> tuple:
        """Retrieve title and abstract given a PMID"""
        params = {
            "db": "pubmed",
            "id": pmid,
            "retmode": "xml",
            "rettype": "abstract"
        }
        
        try:
            fetch_response = requests.get(self.efetch_url, params=params, timeout=10)
            xml_content = fetch_response.text
            
            title_match = re.search(r'<ArticleTitle>(.*?)</ArticleTitle>', xml_content, re.DOTALL)
            title = title_match.group(1).strip() if title_match else None
            
            abstract = self._extract_abstract_from_xml(xml_content)
            
            return title, abstract
            
        except Exception as e:
            print(f"   Error retrieving PMID {pmid}: {e}")
            return None, None
    
    # NON-RELEVANT: topic -> esearch pubmed (idlist) -> efetch pubmed -> title and pmid -> abstract
    
    def create_complete_dataset(self, excel_file: str = "publications.xlsx", 
                              non_relevant_topic: str = "cancer genomics",
                              n_results: int = 50) -> pd.DataFrame:
        """Create complete dataset combining relevant and non-relevant documents"""
        print("Creating complete dataset...")
        
        relevant_data = self.get_relevant_dataset(excel_file, n_results)
        n_relevant = len(relevant_data)
        non_relevant_data = self.get_non_relevant_dataset(non_relevant_topic, n_relevant)
        
        all_data = relevant_data + non_relevant_data
        
        if not all_data:
            print("No data collected!")
            return pd.DataFrame()
        
        df = pd.DataFrame(all_data)
        
        print(f"\nDataset Summary:")
        print(f"   Total documents: {len(df)}")
        print(f"   Relevant: {len(relevant_data)}")
        print(f"   Non-relevant: {len(non_relevant_data)}")
        
        return df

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

# === DATA COLLECTION FUNCTIONS ===
def collect_training_data():
    """Collect data for training"""
    print("Initializing PubMedBERT Information Retrieval System")
    print(f"Using device: {device}")
    
    collector = PubMedDataCollector()
    
    df = collector.create_complete_dataset(
        excel_file="publications.xlsx",
        non_relevant_topic=NON_RELEVANT_TOPIC,
        n_results=N_RESULTS
    )
    
    if df.empty:
        print("Unable to create dataset for training")
        return None, None, None
    
    texts = []
    labels = []
    
    for _, row in df.iterrows():
        combined_text = f"{row['title']} [SEP] {row['abstract']}"
        texts.append(combined_text)
        
        label = 1 if row['label'] == 'relevant' else 0
        labels.append(label)
    
    # Save dataset
    df.to_excel("complete_dataset.xlsx", index=False)
    print("Dataset saved to complete_dataset.xlsx")
    
    return texts, labels, df

# === TRAINING FUNCTIONS ===
def create_data_splits(texts, labels):
    """Create splits for training/validation/test"""
    print("\nPHASE 3: Creating data splits...")
    
    texts_train_val, texts_test, labels_train_val, labels_test = train_test_split(
        texts, labels, test_size=0.15, random_state=42, stratify=labels
    )
    
    texts_train, texts_val, labels_train, labels_val = train_test_split(
        texts_train_val, labels_train_val, test_size=0.176, random_state=42, stratify=labels_train_val
    )
    
    print(f"Dataset splits:")
    print(f"   - Training: {len(texts_train)} samples")
    print(f"   - Validation: {len(texts_val)} samples")
    print(f"   - Testing: {len(texts_test)} samples")
    
    return (texts_train, texts_val, texts_test), (labels_train, labels_val, labels_test)

def train_model(texts_train, texts_val, labels_train, labels_val, tokenizer):
    """Train the PubMedBERT model"""
    print("\nPHASE 7: Training model...")
    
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

def evaluate_model(model, texts_test, labels_test, tokenizer):
    """Evaluate the model on test set"""
    print("\nPHASE 8: Evaluating model...")
    
    test_dataset = BiomedDataset(texts_test, labels_test, tokenizer, MAX_LENGTH)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    model.eval()
    predictions = []
    true_labels = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            batch_predictions = torch.argmax(outputs, dim=1)
            
            predictions.extend(batch_predictions.cpu().numpy())
            true_labels.extend(labels.cpu().numpy())
    
    accuracy = accuracy_score(true_labels, predictions)
    print(f"\nFinal Test Accuracy: {accuracy:.4f}")
    
    class_names = ['Non-Relevant', 'Relevant']
    report = classification_report(true_labels, predictions, target_names=class_names)
    print(f"\nClassification Report:")
    print(report)
    
    cm = confusion_matrix(true_labels, predictions)
    print(f"\nConfusion Matrix:")
    print(cm)
    
    return accuracy, report, cm

def save_model(model, tokenizer, accuracy, report):
    """Save the trained model"""
    print("\nPHASE 9: Saving model...")
    
    model_dir = "pubmedbert_classifier"
    os.makedirs(model_dir, exist_ok=True)
    
    torch.save(model.state_dict(), os.path.join(model_dir, "model.pth"))
    tokenizer.save_pretrained(model_dir)
    
    training_info = {
        'model_name': MODEL_NAME,
        'max_length': MAX_LENGTH,
        'batch_size': BATCH_SIZE,
        'epochs': EPOCHS,
        'learning_rate': LEARNING_RATE,
        'test_accuracy': accuracy,
        'classification_report': report,
        'timestamp': datetime.now().isoformat()
    }
    
    with open(os.path.join(model_dir, "training_info.pkl"), "wb") as f:
        pickle.dump(training_info, f)
    
    print(f"Model saved to {model_dir}/")



def main():
    """Main function of the ML system"""
    print("PubMedBERT Information Retrieval System")
    print("=" * 60)
    
    # Data collection
    texts, labels, df = collect_training_data()
    
    if texts is None:
        return
    
    # Data splits
    (texts_train, texts_val, texts_test), (labels_train, labels_val, labels_test) = create_data_splits(texts, labels)
    
    # Tokenizer and model preparation
    print("\nPHASE 4-6: Loading PubMedBERT tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    # Training
    model = train_model(texts_train, texts_val, labels_train, labels_val, tokenizer)
    
    # Evaluation
    accuracy, report, cm = evaluate_model(model, texts_test, labels_test, tokenizer)
    
    # Save model
    save_model(model, tokenizer, accuracy, report)
    
    print(f"\nPubMedBERT system training completed!")
    print(f"   Final accuracy: {accuracy:.4f}")
    print(f"   Model saved for future predictions")
    print(f"\nNext steps:")
    print(f"   Use predictor: python pubmedbert_predictor.py")

if __name__ == "__main__":
    main()
# Biomedical Information Retrieval System with PubMedBERT

A biomedical information retrieval system that leverages PubMedBERT for classifying research papers on polyphenol-related topics. The system uses transformer-based neural networks to automatically distinguish between relevant and non-relevant biomedical literature.

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Install Dependencies

Before running any scripts, install the required packages:

```bash
pip install -r requirements.txt
```

This will install all necessary dependencies including:

- `torch>=1.9.0` - PyTorch deep learning framework
- `transformers>=4.21.0` - Hugging Face transformers library
- `scikit-learn>=1.0.0` - Machine learning metrics and utilities
- `pandas>=1.3.0` - Data manipulation and analysis
- `numpy>=1.21.0` - Numerical computing
- `requests>=2.25.0` - HTTP library for API calls
- `openpyxl>=3.0.9` - Excel file reading/writing
- `matplotlib>=3.5.0` - Plotting and visualization
- `seaborn>=0.11.0` - Statistical data visualization
- `tqdm>=4.62.0` - Progress bars

### API Configuration

The system requires a PubMed API key for optimal performance. The API key is already configured in the code, but you can modify it in `create_dataset.py` if needed.

## Purpose

This system addresses the challenge of efficiently screening large volumes of biomedical literature to identify papers relevant to polyphenol research. It automates the manual process of literature review by providing intelligent classification and ranking of scientific publications.

## Key Features

- **PubMedBERT Integration**: Fine-tuned biomedical transformer model (110M parameters)
- **Automated Data Collection**: Multi-source harvesting from PubMed and Europe PMC APIs
- **Comprehensive Evaluation**: Both classification and ranking metrics (MAP, MPR, NDCG)
- **Balanced Dataset Generation**: Smart query strategies for equal class representation
- **Production Ready**: Clean codebase with proper error handling and documentation

## System Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Data Source   │    │   ML Pipeline    │    │   Evaluation    │
├─────────────────┤    ├──────────────────┤    ├─────────────────┤
│ PubMed API      │────┤ PubMedBERT       │────┤ Classification  │
│ Europe PMC API  │    │ Tokenization     │    │ Ranking Metrics │
│ Excel Files     │    │ Fine-tuning      │    │ Visualizations  │
└─────────────────┘    └──────────────────┘    └─────────────────┘
```

## Project Structure

```
bioinfo/
├── create_dataset.py           # Data collection from PubMed/Europe PMC APIs
├── train_model.py             # Main training script with ranking metrics
├── train_model_comparison.py  # Benchmark-based training and evaluation
├── demo.py                    # Interactive prediction interface
├── create_benchmark.py        # Creates benchmark dataset for evaluation
├── pubmedbert_system.py       # Complete integrated training system
├── publications.xlsx          # Source publication metadata
├── complete_dataset.xlsx      # Generated balanced training dataset
└── pubmedbert_classifier/     # Trained model and artifacts directory
```

### Core Scripts Description

#### `create_dataset.py`

- **Purpose**: Automated data collection from biomedical databases
- **Functionality**:
  - Retrieves abstracts from PubMed API using publication titles
  - Implements Europe PMC fallback for failed queries
  - Generates balanced datasets with smart query strategies
  - Handles API rate limiting and error recovery

#### `train_model.py`

- **Purpose**: Main training pipeline with comprehensive evaluation
- **Functionality**:
  - Fine-tunes PubMedBERT for binary classification
  - Implements both classification and ranking metrics
  - Generates confusion matrices and ROC curves
  - Saves trained models with training metadata

#### `train_model_comparison.py`

- **Purpose**: Benchmark-based evaluation system
- **Functionality**:
  - Separates benchmark data from training/validation sets
  - Provides unbiased performance evaluation
  - Ensures no data leakage between train and test

#### `create_benchmark.py`

- **Purpose**: Creates evaluation benchmark datasets
- **Functionality**:
  - Merges multiple data sources for comprehensive evaluation
  - Ensures balanced representation of both classes
  - Generates standardized test sets for comparison

#### `pubmedbert_system.py`

- **Purpose**: Complete integrated system
- **Functionality**:
  - Combines data collection and training in single workflow
  - Provides end-to-end automation
  - Suitable for batch processing and retraining

## Technical Architecture

### Data Pipeline

1. **Collection**: Multi-source API harvesting with intelligent fallback
2. **Processing**: Text normalization and quality filtering
3. **Balancing**: Strategic sampling for equal class representation
4. **Splitting**: Stratified train/validation/test division

### Model Pipeline

1. **Tokenization**: PubMedBERT-specific text preprocessing
2. **Fine-tuning**: Transformer parameter optimization
3. **Evaluation**: Multi-metric performance assessment
4. **Serialization**: Model saving with reproducibility metadata

## Usage Examples

### Quick Start

1. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```
2. **Collect data** (optional - dataset already provided):

   ```bash
   python create_dataset.py
   ```
3. **Train the model**:

   ```bash
   python train_model.py             # Standard training with ranking metrics
   python train_model_comparison.py  # Training with benchmark evaluation
   ```
4. **Create custom benchmark** (optional):

   ```bash
   python create_benchmark.py
   ```

</div>

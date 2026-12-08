#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Create Common Benchmark - v3 (Hybrid)

This script creates a balanced benchmark (174 + 174):

1.  PART 1: RELEVANT (from overlap)
    - Loads 'master_dataset_pulito.csv' and 'complete_dataset.xlsx'.
    - Finds common RELEVANT samples (based on abstract).
    - Selects random sample of max 174 relevant and assigns label 1.

2.  PART 2: NON-RELEVANT (from PubMed)
    - Imports 'PubMedDataCollector' class from 'create_dataset.py'.
    - Downloads 174 new NON-RELEVANT samples from PubMed.
    - Assigns label 0.

3.  PART 3: FINAL
    - Combines, shuffles and saves data in 'benchmark.xlsx'.
"""

import pandas as pd
import re
import os
import sys
import time

# === MODIFICATION: Import download logic from create_dataset.py ===
# Make sure 'create_dataset.py' is in the same folder!
try:
    # Import class and API KEY (required for the class)
    from create_dataset import PubMedDataCollector, API_KEY
except ImportError:
    print("CRITICAL ERROR: Cannot import 'PubMedDataCollector' from 'create_dataset.py'.", file=sys.stderr)
    print("Make sure 'create_dataset.py' is in the same folder as this script.", file=sys.stderr)
    sys.exit(1)
# === END MODIFICATION ===


# --- File names ---
FILE_ALEX = "master_dataset_pulito.csv"
FILE_TEST = "complete_dataset.xlsx"
OUTPUT_FILE = "benchmark.xlsx"

# --- Benchmark Parameters ---
N_SAMPLES_PER_CLASS = 174
RANDOM_STATE = 42

def normalize_abstract(text):
    """
    Function to clean and normalize abstract text.
    """
    if not isinstance(text, str):
        return ""
    text = re.sub(r'[\n\t\r]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    text = text.lower().strip()
    return text

def load_dataframes():
    """Load the two input DataFrames."""
    print("Starting script for benchmark creation...")

    # --- Loading File 1 (Alex) ---
    print(f"Loading {FILE_ALEX}...")
    try:
        df_alex = pd.read_csv(FILE_ALEX)
    except FileNotFoundError:
        print(f"ERROR: File '{FILE_ALEX}' not found.", file=sys.stderr)
        return None, None
    except Exception as e:
        print(f"Error during loading of {FILE_ALEX}: {e}", file=sys.stderr)
        return None, None

    # --- Loading File 2 (Test/Complete) ---
    print(f"Loading {FILE_TEST}...")
    try:
        df_test = pd.read_excel(FILE_TEST)
    except FileNotFoundError:
        print(f"ERROR: File '{FILE_TEST}' not found.", file=sys.stderr)
        return None, None
    except ImportError:
        print(f"ERROR: To read file {FILE_TEST}, the 'openpyxl' library is required.", file=sys.stderr)
        print("Please install it by running: pip install openpyxl", file=sys.stderr)
        return None, None
    except Exception as e:
        print(f"Error during loading of {FILE_TEST}: {e}", file=sys.stderr)
        return None, None

    print("Files loaded successfully.")
    return df_alex, df_test

def get_common_relevant_samples(df_alex, df_test, n_samples):
    """
    Find RELEVANT samples common to both datasets.
    """
    print(f"\n--- PART 1: Searching for {n_samples} common RELEVANT samples ---")

    # --- 1. df_alex preparation ---
    if 'label' not in df_alex.columns:
        print(f"ERROR: Column 'label' not found in {FILE_ALEX}", file=sys.stderr)
        return pd.DataFrame()
    df_alex_relevant = df_alex[df_alex['label'] == 1].copy()

    if 'text' in df_alex_relevant.columns:
        df_alex_relevant.rename(columns={'text': 'abstract'}, inplace=True)
    elif 'abstract' not in df_alex_relevant.columns:
        print(f"ERROR: Column 'text' or 'abstract' not found in {FILE_ALEX}", file=sys.stderr)
        return pd.DataFrame()

    df_alex_relevant['abstract_norm'] = df_alex_relevant['abstract'].apply(normalize_abstract)
    print(f"Found {len(df_alex_relevant)} samples labeled '1' in {FILE_ALEX}.")

    # --- 2. df_test preparation ---
    if 'label' not in df_test.columns:
        print(f"ERROR: Column 'label' not found in {FILE_TEST}", file=sys.stderr)
        return pd.DataFrame()
    df_test_relevant = df_test[df_test['label'] == 'relevant'].copy()

    if 'abstract' not in df_test_relevant.columns:
        print(f"ERROR: Column 'abstract' not found in {FILE_TEST}", file=sys.stderr)
        return pd.DataFrame()

    df_test_relevant['abstract_norm'] = df_test_relevant['abstract'].apply(normalize_abstract)
    print(f"Found {len(df_test_relevant)} samples labeled 'relevant' in {FILE_TEST}.")

    # --- 3. Merge ---
    print("Searching for common samples (join on abstract)...")
    common_samples = pd.merge(
        df_test_relevant,
        df_alex_relevant[['abstract_norm']],
        on='abstract_norm',
        how='inner'
    )

    n_found = len(common_samples)
    print(f"Found {n_found} common relevant samples.")

    if n_found == 0:
        print("WARNING: No common relevant samples found.", file=sys.stderr)
        return pd.DataFrame()

    # --- 4. Sampling ---
    n_to_take = min(n_samples, n_found)
    if n_to_take < n_samples:
        print(f"WARNING: Found only {n_found} common samples. {n_to_take} will be used instead of the requested {n_samples}.")
    else:
        print(f"Sampling {n_to_take} random elements...")

    df_final_samples = common_samples.sample(n=n_to_take, random_state=RANDOM_STATE)

    if 'title' not in df_final_samples.columns:
        df_final_samples['title'] = ""

    # Assign final numeric label
    df_final_samples['label'] = 1

    return df_final_samples[['title', 'abstract', 'label']]

def download_non_relevant_samples(n_samples):
    """
    Download N NON-RELEVANT samples from PubMed.
    """
    print(f"\n--- PART 2: Downloading {n_samples} NON-RELEVANT samples from PubMed ---")

    try:
        collector = PubMedDataCollector(api_key=API_KEY)
        # The 'get_non_relevant_dataset' function is the one you provided
        # Returns a list of dictionaries
        data_list = collector.get_non_relevant_dataset(n_results=n_samples)
    except Exception as e:
        print(f"ERROR during non-relevant download: {e}", file=sys.stderr)
        return pd.DataFrame()

    if not data_list:
        print("WARNING: No non-relevant samples downloaded from PubMed.", file=sys.stderr)
        return pd.DataFrame()

    df_non_relevant = pd.DataFrame(data_list)

    # The function returns 'label' as 'non_relevant', we want it numeric
    df_non_relevant['label'] = 0

    print(f"Download completed. Downloaded {len(df_non_relevant)} non-relevant samples.")
    return df_non_relevant[['title', 'abstract', 'label']]


def main():
    df_alex, df_test = load_dataframes()
    if df_alex is None or df_test is None:
        return

    # --- 1. Get RELEVANT samples (from merge) ---
    df_relevant_benchmark = get_common_relevant_samples(
        df_alex,
        df_test,
        n_samples=N_SAMPLES_PER_CLASS
    )

    # --- 2. Get NON-RELEVANT samples (from PubMed) ---
    # Decide how many to download: either 174, or the same number of relevant
    # that we *actually* found, to keep it balanced.
    # Use the number of relevant found.

    n_relevant_found = len(df_relevant_benchmark)

    if n_relevant_found == 0:
        print("\nNo RELEVANT samples found. Cannot create a benchmark.", file=sys.stderr)
        return

    print(f"\nFound {n_relevant_found} relevant. Now downloading {n_relevant_found} non-relevant...")

    df_non_relevant_benchmark = download_non_relevant_samples(
        n_samples=n_relevant_found
    )

    # --- 3. Combine and Save ---
    df_final = pd.concat([df_relevant_benchmark, df_non_relevant_benchmark])

    if df_final.empty:
        print("\nNo samples were found or downloaded.", file=sys.stderr)
        print("The benchmark file will not be created.", file=sys.stderr)
        return

    print(f"\n--- PART 3: Final Benchmark Creation ---")
    print(f"  Relevant Samples (from merge): {len(df_relevant_benchmark)}")
    print(f"  Non-Relevant Samples (from PubMed): {len(df_non_relevant_benchmark)}")
    print(f"  Total: {len(df_final)}")

    # Shuffle the final DataFrame
    df_final_shuffled = df_final.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    try:
        # Save in .xlsx format
        df_final_shuffled.to_excel(OUTPUT_FILE, index=False, engine='openpyxl')
        print(f"\nHybrid benchmark successfully saved to: {OUTPUT_FILE}")
    except ImportError:
        print("\nERROR: The 'openpyxl' library is required to save in .xlsx format.", file=sys.stderr)
        print("Please install it by running: pip install openpyxl", file=sys.stderr)
    except Exception as e:
        print(f"\nUnknown error during saving: {e}", file=sys.stderr)

if __name__ == "__main__":
    main()
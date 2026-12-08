#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PubMedBERT - Data Collection Script

This script collects data from PubMed API (with Europe PMC fallback)
to create a training dataset and saves it to 'complete_dataset.xlsx'.
Saves papers not found to 'failed_to_find.xlsx'.
"""

import pandas as pd
import requests
import time
import re
from typing import Optional, List, Dict
import os

# === CONFIG ===
# MODIFICATION 1: Set N_RESULTS to None to process ALL papers
#    If you want to return to a limit, set a number (e.g. N_RESULTS = 100)
N_RESULTS = None
# API KEY for 10 requests/sec (PubMed only)
API_KEY = "" //insert here your key

# === DATA COLLECTION CLASS ===
class PubMedDataCollector:
    # Class for collecting data from PubMed & Europe PMC API
    # - get_abstract_by_title() - Search abstract by title (PubMed)
    # - get_abstract_by_title_europepmc() - Search abstract by title (Europe PMC)
    # - get_relevant_dataset() - Load from your Excel file
    # - get_non_relevant_dataset() - Download non-relevant documents
    # - create_complete_dataset() - Combine everything

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key

        # Set delay based on API key presence (for PubMed)
        self.delay = 0.11 if api_key else 0.35
        # Delay for Europe PMC (generally more permissive)
        self.delay_epmc = 0.1

        self.esearch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        self.efetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        self.europepmc_url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

    def _clean_html_tags(self, text: str) -> str:
        """Remove simple HTML tags from a string."""
        if not text:
            return ""
        clean = re.compile('<.*?>')
        return re.sub(clean, '', text).strip()

    def get_abstract_by_title(self, title: str) -> Optional[str]:
        """Search for an article by title on PubMed and return the abstract"""
        search_strategies = [
            f'"{title}"[Title]',
            f'"{title}"',
            title
        ]

        idlist = []

        for strategy in search_strategies:
            params = {
                "db": "pubmed",
                "term": strategy,
                "retmode": "json"
            }
            if self.api_key:
                params["api_key"] = self.api_key

            try:
                search_response = requests.get(self.esearch_url, params=params, timeout=10)
                search_response.raise_for_status() # Check HTTP errors
                data = search_response.json()

                # === DEBUG ADDED ===
                # Print search response to see if it finds IDs
                print(f"\n   [DEBUG PubMed Search] Strategy: {strategy}")
                print(f"   [DEBUG PubMed Search] Response JSON: {data}")
                # === END DEBUG ===

                idlist = data.get("esearchresult", {}).get("idlist", [])

                if idlist:
                    print(f"   [DEBUG PubMed Search] Found PMIDs: {idlist}")
                    break

                time.sleep(self.delay) # Delay even if not found, to avoid overloading

            except Exception as e:
                # === DEBUG ADDED ===
                print(f"   [DEBUG PubMed Search] Error: {e}")
                # === END DEBUG ===
                time.sleep(self.delay) # Delay in case of error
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
        if self.api_key:
            params["api_key"] = self.api_key

        try:
            fetch_response = requests.get(self.efetch_url, params=params, timeout=10)
            fetch_response.raise_for_status()
            xml_content = fetch_response.text

            # === DEBUG ADDED ===
            # Print XML snippet to see if abstract is present
            print(f"   [DEBUG PubMed Fetch] XML Snippet (PMID {pmid}): {xml_content[:1000]}...")
            # === END DEBUG ===

            abstract = self._extract_abstract_from_xml(xml_content)
            time.sleep(self.delay)
            return abstract

        except Exception as e:
            # === DEBUG ADDED ===
            print(f"   [DEBUG PubMed Fetch] Error retrieving abstract (PMID {pmid}): {e}")
            # === END DEBUG ===
            time.sleep(self.delay)
            return None

    def get_abstract_by_title_europepmc(self, title: str) -> Optional[str]:
        """Search for an article by title on Europe PMC and return the abstract"""
        search_strategies = [
            f'TITLE:"{title}"',
            f'"{title}"',
            title
        ]

        result_list = []

        for strategy in search_strategies:
            params = {
                "query": strategy,
                "format": "json",
                "resultType": "core"
            }

            try:
                response = requests.get(self.europepmc_url, params=params, timeout=10)
                response.raise_for_status()
                data = response.json()

                # === DEBUG ADDED ===
                print(f"\n   [DEBUG EPMC Search] Strategy: {strategy}")
                print(f"   [DEBUG EPMC Search] Response JSON: {data}")
                # === END DEBUG ===

                result_list = data.get("resultList", {}).get("result", [])

                if result_list:
                    print(f"   [DEBUG EPMC Search] Found {len(result_list)} results.")
                    break

                time.sleep(self.delay_epmc)

            except Exception as e:
                # === DEBUG AGGIUNTO ===
                print(f"   [DEBUG EPMC Search] Error: {e}")
                # === FINE DEBUG ===
                time.sleep(self.delay_epmc)
                continue

        if not result_list:
            return None

        try:
            # === DEBUG AGGIUNTO ===
            # Stampa il primo risultato per vedere se contiene 'abstractText'
            print(f"   [DEBUG EPMC Parse] First result data: {result_list[0]}")
            # === FINE DEBUG ===

            # Tenta di estrarre l'abstract dal primo risultato
            abstract_text = result_list[0].get('abstractText')
            if abstract_text:
                # Pulisce l'abstract da eventuali tag HTML
                cleaned_abstract = self._clean_html_tags(abstract_text)
                time.sleep(self.delay_epmc)
                return cleaned_abstract
            else:
                print("   [DEBUG EPMC Parse] 'abstractText' field is missing or empty in the first result.")
                time.sleep(self.delay_epmc)
                return None
        except Exception as e:
            # === DEBUG AGGIUNTO ===
            print(f"   [DEBUG EPMC Parse] Error parsing abstract: {e}")
            # === FINE DEBUG ===
            time.sleep(self.delay_epmc)
            return None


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
                    self._clean_html_tags(match.strip()) for match in abstract_matches
                    if match.strip()
                ])
        return abstract

    # MODIFICATION 2: Changed 'max_results: int' to 'max_results: Optional[int]'
    #    Questo permette alla funzione di accettare 'None' come valore.
    def get_relevant_dataset(self, excel_file: str = "publications.xlsx", max_results: Optional[int] = 50) -> List[Dict[str, str]]:
        """Load relevant dataset from Excel file and retrieve abstracts (PubMed + Europe PMC fallback)"""
        print("PHASE 1: Collecting relevant documents...")

        try:
            df = pd.read_excel(excel_file)
        except FileNotFoundError:
            print(f"File {excel_file} not found!")
            return []
        except Exception as e:
            print(f"Error reading {excel_file}: {e}")
            return []

        relevant_data = []
        failed_papers = [] # Lista per i paper non trovati

        for index, row in df.iterrows():
            # MODIFICATION 3: Added 'max_results is not None'
            #    This check now stops the loop ONLY IF max_results is a number
            #    and that number has been reached. If max_results is None, the loop continues.
            if max_results is not None and len(relevant_data) >= max_results:
                print(f"Reached max results limit ({max_results}).")
                break

            title = str(row.get('title', '')).strip()
            if not title or title.lower() == 'nan':
                continue

            print(f"Processing {index+1}/{len(df)}: {title[:60]}...")

            # 1. Prova con PubMed
            abstract = self.get_abstract_by_title(title)

            # 2. Se PubMed fallisce, prova con Europe PMC
            if not abstract:
                print("   PubMed failed, trying Europe PMC...")
                abstract = self.get_abstract_by_title_europepmc(title)

            # 3. Controlla il risultato finale
            if abstract:
                relevant_data.append({
                    'title': title,
                    'abstract': abstract,
                    'label': 'relevant'
                })
            else:
                print(f"   Abstract NOT FOUND on both services: {title}")
                # Aggiunge l'intera riga del file Excel originale ai fallimenti
                failed_papers.append(row.to_dict())

        print(f"\nCollected {len(relevant_data)} relevant documents")

        # Salva i paper non trovati in un file separato
        if failed_papers:
            output_failed_file = "failed_to_find.xlsx"
            print(f"Saving {len(failed_papers)} failed papers to {output_failed_file}...")
            try:
                failed_df = pd.DataFrame(failed_papers)
                failed_df.to_excel(output_failed_file, index=False)
                print(f"Successfully saved failed papers.")
            except Exception as e:
                print(f"ERROR: Could not save failed papers file: {e}")

        return relevant_data

    def get_non_relevant_dataset(self, n_results: int = 50) -> List[Dict[str, str]]:
        """Collect non-relevant documents randomly (solo PubMed)"""
        print("PHASE 2: Collecting non-relevant documents...")

        if n_results <= 0:
            print("   Skipping non-relevant collection (0 requested).")
            return []

        # Query per escludere i termini rilevanti da un pool molto ampio
        excluded_terms = "polyphenol OR antioxidant OR phenolic OR flavonoid"

        # Usiamo un range di date ampio (dal 2015 ad oggi) come pool
        # da cui pescare "casualmente". Questo pool contiene milioni di articoli.
        search_query = f'("2000/01/01"[Date - Publication] : "2025/12/31"[Date - Publication]) NOT ({excluded_terms})'

        params = {
            "db": "pubmed",
            "term": search_query,
            "retmax": n_results * 2,  # Moltiplicatore per avere margine
            "retmode": "json",
            # Aggiungiamo il parametro 'sort=random' per
            # assicurarci che i risultati siano casuali
            "sort": "random"
        }
        if self.api_key:
            params["api_key"] = self.api_key

        try:
            search_response = requests.get(self.esearch_url, params=params, timeout=15)
            search_response.raise_for_status()
            data = search_response.json()
            idlist = data.get("esearchresult", {}).get("idlist", [])
        except Exception as e:
            print(f"Error in non-relevant search: {e}")
            return []

        if not idlist:
            print(f"No non-relevant results found for query.")
            return []

        non_relevant_data = []
        processed = 0

        for pmid in idlist:
            if len(non_relevant_data) >= n_results:
                break

            processed += 1
            print(f"Processing non-relevant {processed}/{len(idlist)}: PMID {pmid}")

            title, abstract = self._get_title_and_abstract_by_pmid(pmid)

            # === MODIFICATION: Check to discard invalid abstracts ===
            is_valid_abstract = False
            if abstract:
                abstract_clean = abstract.strip().lower()
                # Discard if empty, or if it's "not available." or "not available"
                if (abstract_clean and
                    abstract_clean != "not available." and
                    abstract_clean != "not available"):
                    is_valid_abstract = True
            # === END MODIFICATION ===

            if is_valid_abstract:
                non_relevant_data.append({
                    'title': title or f"Article PMID {pmid}",
                    'abstract': abstract,
                    'label': 'non_relevant'
                })
            else:
                # If the abstract is not valid, we discard it and print it
                # The loop will continue searching to fill the "hole"
                print(f"   Skipping PMID {pmid}. Abstract is missing or 'Not available'.")

            time.sleep(self.delay) # Delay di PubMed

        print(f"Collected {len(non_relevant_data)} non-relevant documents")
        return non_relevant_data

    def _get_title_and_abstract_by_pmid(self, pmid: str) -> tuple:
        """Retrieve title and abstract given a PMID (solo PubMed)"""
        params = {
            "db": "pubmed",
            "id": pmid,
            "retmode": "xml",
            "rettype": "abstract"
        }
        if self.api_key:
            params["api_key"] = self.api_key

        try:
            fetch_response = requests.get(self.efetch_url, params=params, timeout=10)
            fetch_response.raise_for_status()
            xml_content = fetch_response.text

            title_match = re.search(r'<ArticleTitle>(.*?)</ArticleTitle>', xml_content, re.DOTALL)
            title = self._clean_html_tags(title_match.group(1)) if title_match else None

            abstract = self._extract_abstract_from_xml(xml_content)

            return title, abstract

        except Exception as e:
            print(f"   Error retrieving PMID {pmid}: {e}")
            return None, None

    # MODIFICATION 2 (twin): Changed 'n_results: int' to 'n_results: Optional[int]'
    #    per coerenza con il valore che riceve da main()
    def create_complete_dataset(self, excel_file: str = "publications.xlsx",
                                n_results: Optional[int] = 50) -> pd.DataFrame:
        """Create complete dataset combining relevant and non-relevant documents"""
        print("Creating complete dataset...")

        # Fase 1: Ottiene i dati rilevanti (questa funzione ora salva anche i fallimenti)
        # If n_results is None, get_relevant_dataset will now process the entire file
        relevant_data = self.get_relevant_dataset(excel_file, n_results)
        n_relevant = len(relevant_data)

        if n_relevant == 0:
            print("WARNING: No relevant documents were found. The dataset will only contain non-relevant documents (if found).")

        # Fase 2: Assicura un dataset bilanciato (o quasi)
        # This logic was already correct:
        # Richiede lo stesso numero di documenti non rilevanti (n_relevant)
        # quanti rilevanti *effettivamente trovati*.
        non_relevant_data = self.get_non_relevant_dataset(n_relevant)

        all_data = relevant_data + non_relevant_data

        if not all_data:
            print("No data collected at all!")
            return pd.DataFrame()

        df = pd.DataFrame(all_data)

        print(f"\nDataset Summary:")
        print(f"   Total documents: {len(df)}")
        print(f"   Relevant: {len(relevant_data)}")
        print(f"   Non-relevant: {len(non_relevant_data)}")

        return df

def main():
    """Main function for data collection"""
    print("Starting PubMed/Europe PMC Data Collection...")
    print("=" * 60)

    # Passa la API_KEY al costruttore
    collector = PubMedDataCollector(api_key=API_KEY)

    # N_RESULTS (globale, ora None) viene passato a create_complete_dataset
    df = collector.create_complete_dataset(
        excel_file="publications.xlsx",
        n_results=N_RESULTS
    )

    if df.empty:
        print("Unable to create dataset. Exiting.")
        return

    # Save dataset
    output_file = "complete_dataset.xlsx"
    df.to_excel(output_file, index=False)
    print(f"\nDataset successfully saved to {output_file}")
    print("Data collection process completed.")

if __name__ == "__main__":
    main()

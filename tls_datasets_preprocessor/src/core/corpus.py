import gzip
import json
import os
import shutil
from pathlib import Path

from tls_datasets_preprocessor.src.config import CORPUS_FILE_NAME


def load_corpus(output_dir: str, domain_name: str = None):
    """https://github.com/RUCAIBox/R1-Searcher/tree/main/wiki_corpus_index_bulid"""
    corpus_path = Path(output_dir, domain_name, CORPUS_FILE_NAME)
    corpus, metadata = [], []
    with open(corpus_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                entry = json.loads(line)
                text = entry.get('text')
                assert len(text) > 0

                # Append
                corpus.append(text)
                metadata.append({
                    'title': entry.get('title'),
                    'date': entry.get('date'),
                })
            except json.JSONDecodeError as e:
                print(f"Error decoding JSON from {corpus_path}: {e}")

    return corpus, metadata

def build_corpora(dataset_dir: str, output_dir: str, tokens_per_chunk: int):
    """https://github.com/RUCAIBox/R1-Searcher/tree/main/wiki_corpus_index_bulid"""

    print(f"Starting preprocessing of directory '{dataset_dir}'...")
    domain_names = [name for name in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, name))]
    assert len(domain_names) > 0, f"No domains found in {dataset_dir}. Please check the directory structure."

    for domain_name in domain_names:
        input_path = os.path.join(dataset_dir, domain_name, "articles.preprocessed.jsonl.gz")
        output_path = os.path.join(output_dir, domain_name, CORPUS_FILE_NAME)

        print(f"Processing '{domain_name}' ({output_path})...")
        os.makedirs(os.path.join(output_dir, domain_name))
        with open(output_path, 'w', encoding='utf-8') as outfile:
            with gzip.open(input_path, 'rt', encoding='utf-8') as gz_file:
                n_lines = 0
                for line in gz_file:
                    n_lines += 1
                    try:
                        article = json.loads(line)
                        title = article.get('title') # always None in T17
                        text = article.get('text')
                        date = article.get('time')

                        tokens = text.split()
                        for i in range(0, len(tokens), tokens_per_chunk):
                            chunk = " ".join(tokens[i:i+tokens_per_chunk])
                            processed_record = {
                                "title": title,
                                "text": chunk,
                                "date": date
                            }
                            outfile.write(json.dumps(processed_record) + '\n')
                    except (json.JSONDecodeError, AttributeError) as e:
                        print(f"Could not process line in {input_path}: {e}")
                print(f"Processed {n_lines} documents for {input_path}.")

        if "wiki" not in dataset_dir:
            print(f"Copying keywords and timelines files from {input_path}...")
            keywords_from_path = os.path.join(dataset_dir, domain_name, "keywords.json")
            timelines_from_path = os.path.join(dataset_dir, domain_name, "timelines.jsonl")
            keywords_to_path = os.path.join(output_dir, domain_name, "keywords.json")
            timelines_to_path = os.path.join(output_dir, domain_name, "timelines.jsonl")

            shutil.copyfile(keywords_from_path, keywords_to_path)
            shutil.copyfile(timelines_from_path, timelines_to_path)

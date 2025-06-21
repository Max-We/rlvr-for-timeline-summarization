import gzip
import json
import os
import pathlib
from pathlib import Path

from tls_datasets_preprocessor.src.config import INPUT_DIR, TOKENS_PER_CHUNK, OUTPUT_DIR


def load_corpus():
    """https://github.com/RUCAIBox/R1-Searcher/tree/main/wiki_corpus_index_bulid"""
    files = sorted(Path(OUTPUT_DIR).glob("*.jsonl"))

    corpus = []
    metadata = []
    for file in files:
        with open(file, 'r', encoding='utf-8') as f:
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
                    print(f"Error decoding JSON from {file}: {e}")

    return corpus, metadata

def build_corpus():
    """https://github.com/RUCAIBox/R1-Searcher/tree/main/wiki_corpus_index_bulid"""

    print(f"Starting preprocessing of directory '{INPUT_DIR}'...")
    domains = os.listdir(INPUT_DIR)
    for domain in domains:
        input_path = os.path.join(INPUT_DIR, domain, "articles.preprocessed.jsonl.gz")
        output_path = os.path.join(OUTPUT_DIR, domain + ".jsonl")

        print(f"Processing '{domain}' ({output_path})...")
        with open(output_path, 'w', encoding='utf-8') as outfile:
            with gzip.open(input_path, 'rt', encoding='utf-8') as gz_file:
                for line in gz_file:
                    try:
                        article = json.loads(line)
                        title = article.get('title') # often None in T17
                        text = article.get('text').replace('\n', ' ')
                        date = article.get('time')

                        tokens = text.split()
                        for i in range(0, len(tokens), TOKENS_PER_CHUNK):
                            chunk = " ".join(tokens[i:i+TOKENS_PER_CHUNK])
                            processed_record = {
                                "title": title,
                                "text": chunk,
                                "date": date
                            }
                            outfile.write(json.dumps(processed_record) + '\n')
                    except (json.JSONDecodeError, AttributeError) as e:
                        print(f"Could not process line in {input_path}: {e}")

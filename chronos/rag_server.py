import argparse
import json
import os
from pathlib import Path

import faiss
from FlagEmbedding import FlagModel
from flask import Flask, request, jsonify

from config import PORT_RAG, HOST, EMBEDDING_MODEL, DATA_DIR

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, choices=['entities', 'crisis', 't17'], help='Dataset used')

def load_corpus(output_dir, domain_name: str = None):
    """https://github.com/RUCAIBox/R1-Searcher/tree/main/wiki_corpus_index_bulid"""
    domain_path = Path(output_dir, domain_name, "corpus.jsonl")
    corpus, metadata = [], []
    with open(domain_path, 'r', encoding='utf-8') as f:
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
                print(f"Error decoding JSON from {domain_path}: {e}")

    return corpus, metadata


def launch_rag_server(indices, corpora, metadatas, model):
    app = Flask(__name__)

    @app.route("/queries", methods=["POST"])
    def query():
        data = request.json

        queries = data["queries"]

        k = data.get("k", 3)
        try:
            assert "domain" in data, "Domain must be specified in the request data."
            domain = data["domain"]
            assert domain in indices, f"Domain '{domain}' not found in indices. Available domains: {list(indices.keys())}"
            index, corpus, metadata = indices[domain], corpora[domain], metadatas[domain]
        except AssertionError as e:
            print(f"Error: {e}")
            return jsonify({"queries": queries, "answers": [], "metadata": []}), 400

        query_embeddings = model.encode_queries(queries)

        all_answers, all_metadata = [], []
        D, I = index.search(query_embeddings, k=k)
        for idx in I:
            answers_for_query = [corpus[i] for i in idx[:k]]
            metadata_for_query = [metadata[i] for i in idx[:k]]
            all_answers.append(answers_for_query)
            all_metadata.append(metadata_for_query)

        return jsonify({"queries": queries, "answers": all_answers, "metadata": all_metadata})

    app.run(host=HOST, port=PORT_RAG, debug=False)
    return app

def run_server(dataset: str):
    dataset_dir = Path(DATA_DIR, dataset)
    domain_names = [name for name in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, name))]
    assert len(domain_names) > 0, f"No domains found in {dataset_dir}. Please check the directory structure."

    corpora, metadatas, indices = {}, {}, {}
    for domain_name in domain_names:
        print(f"Loading corpus and index for domain '{domain_name}'...")
        corpus, metadata = load_corpus(dataset_dir, domain_name)
        corpora[domain_name] = corpus
        metadatas[domain_name] = metadata
        index = faiss.read_index(f"{dataset_dir}/{domain_name}/index.bin")
        indices[domain_name] = index

    print("Loading model...")
    model = FlagModel(
        model_name_or_path=EMBEDDING_MODEL,
        query_instruction_for_retrieval="Represent this sentence for searching relevant passages:",
        use_fp16=False,
    )

    print("Launching RAG server...")
    app = launch_rag_server(indices, corpora, metadatas, model)
    return app

if __name__ == "__main__":
    args = parser.parse_args()
    run_server(args.dataset)

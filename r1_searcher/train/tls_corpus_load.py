import json
from pathlib import Path

from flask import Flask, request, jsonify
import faiss
import numpy as np
from FlagEmbedding import FlagModel
import os
import time
import sys
import argparse
from collections import defaultdict
# os.environ["CUDA_VISIBLE_DEVICES"] = "2"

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


def launch_rag_server(indices, corpora, metadatas, model, host, port):
    app = Flask(__name__)

    @app.route("/queries", methods=["POST"])
    def query():
        data = request.json
        queries = data.get("queries")
        domains = data.get("domains")
        k = data.get("k", 3)

        # --- Validation ---
        if not queries or not domains or len(queries) != len(domains):
            return jsonify({"error": "Mismatch between 'queries' and 'domains' lists or lists are empty."}), 400

        for domain in set(domains):
            if domain not in indices:
                return jsonify({"error": f"Domain '{domain}' not found. Available: {list(indices.keys())}"}), 400
        # --- End Validation ---

        # 1. Encode all queries in a single batch for efficiency.
        query_embeddings = model.encode_queries(queries)

        # 2. Group queries and embeddings by domain to perform batch searches.
        # Keep track of original indices to reconstruct the response order.
        domain_groups = defaultdict(lambda: {"embeddings": [], "original_indices": []})
        for i, domain in enumerate(domains):
            domain_groups[domain]["embeddings"].append(query_embeddings[i])
            domain_groups[domain]["original_indices"].append(i)

        # Prepare final results list, ordered like the original query list.
        all_answers = [None] * len(queries)
        all_metadata = [None] * len(queries)

        # 3. Process each domain group as a batch.
        for domain, group in domain_groups.items():
            index = indices[domain]
            corpus = corpora[domain]
            metadata = metadatas[domain]

            # Convert list of embeddings to a 2D numpy array for FAISS.
            embeddings_array = np.vstack(group["embeddings"])

            # 4. Perform a batch search on the current domain's index.
            D, I = index.search(embeddings_array, k)

            # 5. Populate the results, placing them back in the correct original positions.
            for i, original_idx in enumerate(group["original_indices"]):
                result_indices = I[i]
                formatted_answers = []
                result_metadata = []
                for j in result_indices:
                    if j != -1:
                        meta = metadata[j]
                        text = corpus[j]
                        date_str = meta.get('date', 'N/A')
                        truncated_date = date_str[:10] if date_str != 'N/A' else 'N/A'
                        formatted_answer = f"title: {meta.get('title', 'N/A')}, publish_time: {truncated_date}, content: {text}"
                        formatted_answers.append(formatted_answer)
                        result_metadata.append(meta)
                all_answers[original_idx] = formatted_answers
                all_metadata[original_idx] = result_metadata

        return jsonify({"queries": queries, "answers": all_answers, "metadata": all_metadata})

    app.run(host=host, port=port, debug=False)
    return app


if __name__ == "__main__":
    dataset = sys.argv[1]
    port = sys.argv[2]
    cuda_id = sys.argv[3]

    model = FlagModel(
        "/input/model/bge-large-en-v1.5",
        query_instruction_for_retrieval="Represent this sentence for searching relevant passages:",
        use_fp16=False,
        devices=[f"cuda:{cuda_id}"]
    )

    print("Model loaded successfully")

    DATA_DIR = "/input/rag_set"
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


    print("Launching RAG server...")
    app = launch_rag_server(indices, corpora, metadatas, model, host="0.0.0.0", port=port)
    print("Ready for queries")

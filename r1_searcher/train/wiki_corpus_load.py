from flask import Flask, request, jsonify
import faiss
import numpy as np
from FlagEmbedding import FlagModel
import os
import time
import sys
import argparse
# os.environ["CUDA_VISIBLE_DEVICES"] = "2"

def load_corpus(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        corpus = file.readlines()
        corpus = [line.strip("\n") for line in corpus]
    return corpus


# Create Flask app
app = Flask(__name__)

@app.route("/queries", methods=["POST"])
def query():
    # Get query vectors from the request
    data = request.json

    queries = data["queries"]

    k = data.get("k", 3)

    # s = time.time()
    query_embeddings = model.encode_queries(queries)

    all_answers = []
    D, I = index.search(query_embeddings, k=k)  # Assume returning the top k results
    for idx in I:
        answers_for_query = [corpus[i] for i in idx[:k]]  # Find the k answers corresponding to the query
        all_answers.append(answers_for_query)  # Store the list of answers for this query

    return jsonify({"queries": queries, "answers": all_answers})


if __name__ == "__main__":
    data_type = sys.argv[1]
    port = sys.argv[2]

    model = FlagModel(
        "/opt/aps/workdir/model/bge-large-en-v1.5",
        query_instruction_for_retrieval="Represent this sentence for searching relevant passages:",
        use_fp16=False,
    )

    print("Model loaded successfully")

    # Load corpus
    if data_type == 'hotpotqa':
        file_path = "/opt/aps/workdir/sht-RAG_RL/train/wiki_server/data/enwiki-20171001-pages-meta-current-withlinks-abstracts.tsv"
    elif data_type =="all":
        file_path ="/opt/aps/workdir/sht-RAG_RL/train/wiki_server/all_wiki/nq/output.tsv"
    elif data_type =="with_2wiki":
        file_path ="/opt/aps/workdir/sht-RAG_RL/train/wiki_server/data/enwiki-20171001-pages-meta-current-withlinks-abstracts_add_2wiki.tsv"
    elif data_type =="kilt":
        file_path ="/opt/aps/workdir/model/kilt_100/wiki_kilt_100_really.tsv"

    else:
        kill
        file_path = "/opt/aps/workdir/input/data/enwiki-20171001-pages-meta-current-withlinks-abstracts.tsv"
    corpus = load_corpus(file_path)

    print(f"Corpus loaded successfully - {len(corpus)}")

    # Load the built index
    if data_type == 'hotpotqa':
        index_path = "/opt/aps/workdir/sht-RAG_RL/train/wiki_server/data/enwiki-abs-index_w_title-bge-large-en-v1.5.bin"
    elif data_type=="all":
        index_path = "/opt/aps/workdir/sht-RAG_RL/train/wiki_server/data/enwiki-all-index_w_title-bge-large-en-v1.5.bin"
    elif data_type =="with_2wiki":
        index_path ="/opt/aps/workdir/sht-RAG_RL/train/wiki_server/data/enwiki-abs-index_w_title_add_2wiki.bin"
    elif data_type =="kilt":
        index_path ="/opt/aps/workdir/model/kilt_100/enwiki_kilt_all.bin"

    else:
        kill
        index_path = "/opt/aps/workdir/sht-RAG_RL/train/wiki_server/data/enwiki-abs-index_w_title-bge-large-en-v1.5.bin"
    index = faiss.read_index(index_path)

    print("Index is ready")
    # /opt/aps/workdir/input/data/enwiki-20171001-pages-meta-current-withlinks-abstracts.tsv

    app.run(host="0.0.0.0", port=port, debug=False)  # Listen on the specified port
    print("Ready for queries")
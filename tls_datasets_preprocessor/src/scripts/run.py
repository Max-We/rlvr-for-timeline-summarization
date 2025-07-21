import argparse
import os
import shutil

from tls_datasets_preprocessor.src.config import INPUT_BASE_DIR, OUTPUT_BASE_DIR
from tls_datasets_preprocessor.src.core.corpus import build_corpora
from tls_datasets_preprocessor.src.core.embedding import embed_corpora
from tls_datasets_preprocessor.src.core.index import process_indices

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, choices=['entities', 'crisis', 't17', 'wiki'], default='t17', help='Dataset used')
parser.add_argument('--model-name', default='BAAI/bge-large-en-v1.5', help='Embedding model name')
parser.add_argument('--tokens-per-chunk', type=int, default=100, help='Chunk size in tokens')

if __name__ == "__main__":
    args = parser.parse_args()

    print("Processing dataset:", args.dataset)
    dataset_dir = f"{INPUT_BASE_DIR}/{args.dataset}"
    output_dir = f"{OUTPUT_BASE_DIR}/{args.dataset}"
    if os.path.exists(output_dir): shutil.rmtree(output_dir)

    print(f"Parsing corpora for each domain...")
    build_corpora(dataset_dir, output_dir, args.tokens_per_chunk)
    print(f"Embedding corpora for each domain...")
    embed_corpora(output_dir, args.model_name)
    print("Processing indices for each domain...")
    process_indices(output_dir)

    # # Test
    # from FlagEmbedding import FlagModel
    # model = FlagModel(
    #     args.model_name,
    #     query_instruction_for_retrieval="Represent this sentence for searching relevant passages:",
    #     use_fp16=False,
    # )
    # queries = ["How old was Michael Jackson?"]
    # query_embeddings = model.encode_queries(queries)
    # corpus, metadata = load_corpus(output_dir, "mj")
    # k = 3
    # index = faiss.read_index(f"{output_dir}/mj/index.bin")
    # all_answers, all_metadata = [], []
    # D, I = index.search(query_embeddings, k=k)
    # print(I)
    # for idx in I:
    #     answers_for_query = [corpus[i] for i in idx[:k]]
    #     metadata_for_query = [metadata[i] for i in idx[:k]]
    #     all_answers.append(answers_for_query)
    #     all_metadata.append(metadata_for_query)
    #
    # print({"queries": queries, "answers": all_answers, "metadata": all_metadata})

import argparse
import os
import shutil

from tls_datasets_preprocessor.src.config import INPUT_BASE_DIR, OUTPUT_BASE_DIR
from tls_datasets_preprocessor.src.core.corpus import build_corpora
from tls_datasets_preprocessor.src.core.embedding import embed_corpora
from tls_datasets_preprocessor.src.core.index import process_indices

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, choices=['open', 'crisis', 't17'], default='t17', help='Dataset used')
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

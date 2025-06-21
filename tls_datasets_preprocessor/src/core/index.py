import os
import pickle

import faiss

from tls_datasets_preprocessor.src.config import EMBEDDINGS_FILE_NAME, INDEX_FILE_NAME


def process_indices(output_dir: str):
    """https://github.com/RUCAIBox/R1-Searcher/tree/main/wiki_corpus_index_bulid"""
    domain_names = [name for name in os.listdir(output_dir) if os.path.isdir(os.path.join(output_dir, name))]
    assert len(domain_names) > 0, f"No domains found in {output_dir}. Please check the directory structure."

    for domain_name in domain_names:
        print(f"Processing domain '{domain_name}'...")
        embeddings_path = os.path.join(output_dir, domain_name, EMBEDDINGS_FILE_NAME)

        with open(embeddings_path, 'rb') as f:
            corpus_embeddings = pickle.load(f)
            print(f"Loaded corpus embeddings from {embeddings_path} with shape of {corpus_embeddings.shape}.")

        print("Creating FAISS index...")
        dim = corpus_embeddings.shape[-1]
        index = faiss.index_factory(dim, 'Flat', faiss.METRIC_INNER_PRODUCT)
        index.add(corpus_embeddings)
        print(f"total number of vectors: {index.ntotal}")

        index_path = os.path.join(output_dir, domain_name, INDEX_FILE_NAME)
        faiss.write_index(index, index_path)
        print(f"Wrote index to {index_path}")

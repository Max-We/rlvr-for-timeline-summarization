import pickle

import faiss

from tls_datasets_preprocessor.src.config import INDEX_PATH, EMBEDDINGS_PATH


def process_index():
    """https://github.com/RUCAIBox/R1-Searcher/tree/main/wiki_corpus_index_bulid"""
    with open(EMBEDDINGS_PATH, 'rb') as f:
        corpus_embeddings = pickle.load(f)
        print(f"Loaded corpus embeddings from {EMBEDDINGS_PATH} with shape of {corpus_embeddings.shape}.")

    print("Creating FAISS index...")
    dim = corpus_embeddings.shape[-1]
    index = faiss.index_factory(dim, 'Flat', faiss.METRIC_INNER_PRODUCT)
    index.add(corpus_embeddings)
    print(f"total number of vectors: {index.ntotal}")

    faiss.write_index(index, INDEX_PATH)
    print(f"Wrote index to {INDEX_PATH}")

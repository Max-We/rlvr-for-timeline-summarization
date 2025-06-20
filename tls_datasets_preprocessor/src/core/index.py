import pickle
from pathlib import Path

import faiss
import numpy as np
import torch

from tls_datasets_preprocessor.src.config import INDEX_PATH, EMBEDDINGS_DIR


def process_index():
    """https://github.com/RUCAIBox/R1-Searcher/tree/main/wiki_corpus_index_bulid"""
    all_corpus_embeddings = []
    first_tensors = []

    # get all .pickle files in EMBEDDINGS_DIR
    embedding_chunks = Path(EMBEDDINGS_DIR).glob("*.pickle")
    for embedding_chunk in embedding_chunks:
        with open(embedding_chunk, 'rb') as f:
            ce = pickle.load(f)
            all_corpus_embeddings.append(ce)
            first_tensor = ce[0]
            first_tensors.append(first_tensor)
            print(f"Loaded corpus embeddings from {embedding_chunk} with shape of {ce.shape}.")

    first_tensors = [torch.tensor(tensor) if isinstance(tensor, np.ndarray) else tensor for tensor in first_tensors]
    are_same = all(torch.equal(first_tensors[0], tensor) for tensor in first_tensors)
    if are_same:
        print("All first tensors are the same.")
    else:
        print("The first tensors are not the same.")

    corpus_embeddings = np.concatenate(all_corpus_embeddings, axis=0)
    print(f"Cat all corpus embeddings with shape of {corpus_embeddings.shape}.")

    dim = corpus_embeddings.shape[-1]
    index = faiss.index_factory(dim, 'Flat', faiss.METRIC_INNER_PRODUCT)
    print(index.is_trained)
    index.add(corpus_embeddings)
    print(f"total number of vectors: {index.ntotal}")

    faiss.write_index(index, INDEX_PATH)
    print(f"Wrote index to {INDEX_PATH}")

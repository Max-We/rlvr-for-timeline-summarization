import pickle

import numpy as np
from FlagEmbedding import FlagModel

from tls_datasets_preprocessor.src.config import EMBEDDING_MODEL, CORPUS_CHUNKS, EMBEDDINGS_DIR
from tls_datasets_preprocessor.src.core.corpus import load_corpus


def embed_corpus():
    """https://github.com/RUCAIBox/R1-Searcher/tree/main/wiki_corpus_index_bulid"""
    corpus, _ = load_corpus()
    print(f"Loaded corpus with {len(corpus)} documents.")

    print("Loading embedding model...")
    model = FlagModel(
        EMBEDDING_MODEL,
        query_instruction_for_retrieval="Represent this sentence for searching relevant passages:",
        use_fp16=False,
    )

    # Split the corpus into manageable chunks
    corpus_chunks = np.array_split(corpus, CORPUS_CHUNKS)

    print(f"Corpus has been split into {len(corpus_chunks)} chunks.")

    for i, chunk in enumerate(corpus_chunks):
        print(f"\n--- Processing chunk {i + 1}/{CORPUS_CHUNKS} ---")

        print(f"Encoding {len(chunk)} documents...")
        corpus_embeddings = model.encode_corpus(list(chunk), batch_size=32, max_length=300)

        print("Shape of the chunk embeddings:", corpus_embeddings.shape)
        print("Data type of the embeddings:", corpus_embeddings.dtype)

        # Define a unique path for each chunk's embeddings
        chunk_save_path = f"{EMBEDDINGS_DIR}/embedding_chunk_{i}.pickle"

        print(f"Saving chunk embeddings to '{chunk_save_path}'...")
        with open(chunk_save_path, 'wb') as f:
            pickle.dump(corpus_embeddings, f)
        print(f"Successfully saved chunk {i + 1}.")

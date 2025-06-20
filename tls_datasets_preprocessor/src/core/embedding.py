import pickle

from FlagEmbedding import FlagModel

from tls_datasets_preprocessor.src.config import EMBEDDING_MODEL, EMBEDDINGS_PATH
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


    print(f"Encoding corpus..")
    corpus_embeddings = model.encode_corpus(list(corpus), batch_size=128, max_length=300) # 4GB vRAM card

    print("Shape of the chunk embeddings:", corpus_embeddings.shape)
    print("Data type of the embeddings:", corpus_embeddings.dtype)

    print(f"Saving chunk embeddings to '{EMBEDDINGS_PATH}'...")
    with open(EMBEDDINGS_PATH, 'wb') as f:
        pickle.dump(corpus_embeddings, f)
    print(f"Successfully saved corpus embeddings")

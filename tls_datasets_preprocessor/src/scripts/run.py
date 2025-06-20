from tls_datasets_preprocessor.src.core.corpus import build_corpus
from tls_datasets_preprocessor.src.core.embedding import embed_corpus
from tls_datasets_preprocessor.src.core.index import process_index

if __name__ == "__main__":
    build_corpus()
    embed_corpus()
    process_index()

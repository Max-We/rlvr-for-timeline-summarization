import os
import pickle
from pathlib import Path

from FlagEmbedding import FlagModel

from tls_datasets_preprocessor.src.config import EMBEDDINGS_FILE_NAME
from tls_datasets_preprocessor.src.core.corpus import load_corpus


def embed_corpora(output_dir: str, model_name_or_path):
    """https://github.com/RUCAIBox/R1-Searcher/tree/main/wiki_corpus_index_bulid"""
    print("Loading embedding model...")
    model = FlagModel(
        model_name_or_path,
        query_instruction_for_retrieval="Represent this sentence for searching relevant passages:",
        use_fp16=False,
    )

    domain_names = [name for name in os.listdir(output_dir) if os.path.isdir(os.path.join(output_dir, name))]
    assert len(domain_names) > 0, f"No domains found in {output_dir}. Please check the directory structure."

    for domain_name in domain_names:
        print(f"Loading corpus for domain '{domain_name}'...")
        embedding_path = Path(output_dir, domain_name, EMBEDDINGS_FILE_NAME)
        corpus, _ = load_corpus(output_dir, domain_name)

        print(f"Embedding corpus for '{domain_name}' with {len(corpus)} documents.")
        corpus_embeddings = model.encode_corpus(list(corpus), batch_size=128, max_length=300) # 4GB vRAM card

        print("Shape of the chunk embeddings:", corpus_embeddings.shape)
        print("Data type of the embeddings:", corpus_embeddings.dtype)

        print(f"Saving embeddings to '{embedding_path}'...")
        with open(embedding_path, 'wb') as f:
            pickle.dump(corpus_embeddings, f)
        print(f"Successfully saved embeddings.")

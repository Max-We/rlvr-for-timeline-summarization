import os
import shutil

DATASET = "t17"
INPUT_BASE_DIR = "/input"
OUTPUT_BASE_DIR = "/output"
INPUT_DIR = f"{INPUT_BASE_DIR}/{DATASET}"
OUTPUT_DIR = f"{OUTPUT_BASE_DIR}/{DATASET}"

# Corpus
TOKENS_PER_CHUNK = 100
# Embedding
CORPUS_CHUNKS = 150
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"
EMBEDDINGS_DIR = f"{OUTPUT_DIR}/embeddings"
# Index
INDEX_PATH = f"{OUTPUT_DIR}/index.bin"

# Clear output dir
if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)
os.makedirs(EMBEDDINGS_DIR) # Ensure embeddings directory exists and at the same time also parents

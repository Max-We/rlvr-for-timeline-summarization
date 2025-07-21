Preprocess the TLS datasets so they can be used for [CHRONOS](https://github.com/Alibaba-NLP/CHRONOS)
and [R1-Searcher](https://github.com/RUCAIBox/R1-Searcher).

## Usage

### Setup

1. Download the TLS-Datasets from [new-tls](https://github.com/complementizer/news-tls?tab=readme-ov-file) and place it at `LOCAL_DATASET`
2. Create a directory `LOCAL_OUTPUT` on your machine, where the resulting files shall be placed
3. Adjust the parameters inside `src/conig.py` to your requirements (e.g. embedding model and chunk-length)

### Execution

After completing the setup, you can run the preprocessing script using the Dockerfile. The local directories will be
mounted from your host so when the container exits, you have the results directly on your machine and not inside the
container. Replace your docker registry and image name as needed.

```bash
docker build -f Dockerfile -t mw2000/tls-preprocessor:latest . && docker push mw2000/tls-preprocessor:latest
docker run --gpus all -v LOCAL_DATASET:/input:ro -v LOCAL_OUTPUT:/output mw2000/tls-preprocessor:latest
```

Notably, this will result in a corpus, metadata and index object.

- index: `faiss` index object for the corpus. This can be used for similarity search and yields an `index`.
- corpus: Array of all chunks. Accessed by the `index`.
- metadata: Array of metadata objects for all chunks. Accessed by the `index`.

#### Wikipedia (optional)

To create a Wikipedia index, you can use the `run_wiki_fetch.py` script before procceeding as described above.

### Tips for development

If your `LOCAL_DATASET` = `tls_datasets_preprocessor/input` and `LOCAL_OUTPUT` =
`tls_datasets_preprocessor/output`, you can also run the container this way for more convenience. This lets you explore
the directories directly from your IDE. The directories are ignored for Git and Docker processes.

```bash
docker run --gpus all -v ./input:/input:ro -v ./output:/output mw2000/tls-preprocessor:latest
```

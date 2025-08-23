# Reinforcement Learning with Verifiable Rewards for Timeline Summarization

> Timeline summarization (TLS) is the task of generating temporally and semantically consistent
> timelines from large collections of documents. Recent approaches, such as CHRONOS
> \citep{wuUnfoldingHeadlineIterative2025}, apply Retrieval-Augmented Generation (RAG) with large
> language models (LLMs) to the TLS domain, yet remain limited by rigid prompting loops and lack of
> strategic reasoning \citep{songR1SearcherIncentivizingSearch2025,chenReSearchLearningReason2025}. In
> parallel, reinforcement learning (RL) has enabled the emergence of Large Reasoning Models (LRMs)
> \citep{deepseek-aiDeepSeekR1IncentivizingReasoning2025,songR1SearcherIncentivizingSearch2025}, which
> can integrate tool usage such as searching for documents into a multi-step reasoning process. This
> thesis explores the application of LRMs with RAG to TLS, introducing specialized reward functions to
> enable an RL training process for generating semantically accurate and temporally coherent
> timelines. Evaluation across multiple TLS datasets (T17, Crisis, Entities) demonstrates that the
> proposed RL training curriculum improves temporal alignment and semantic accuracy, highlighting the
> potential of verifiable rewards in TLS. Future work may extend training time and data and refine
> reward functions to further close the gap to the RAG-based state-of-the-art CHRONOS.

## Repository structure

- `tls_datasets_preprocessor`: Code for preprocessing the TLS datasets for use in the retrieval system (used in CHRONOS and R1-Searcher).
- `chronos`: Extended code for CHRONOS, including data processing, model training, and evaluation. Original repository: [Alibaba-NLP/CHRONOS](https://github.com/Alibaba-NLP/CHRONOS)
- `r1_searcher`: Extended code for R1-Searcher, including data processing, model training, and evaluation. Original repository: [RUCAIBox/R1-Searcher](https://github.com/RUCAIBox/R1-Searcher)
- `data`: Full evaluation outputs and ground truth data for all reported quantitative results. These may be evaluated using the `r1_searcher/run_eval_score.py` script, which calculates ROUGE scores and significance tests.

## Implementation details

The implementation details are summarized at a high level in the readme files of the respective subdirectories:

*   [`tls_datasets_preprocessor/README.md`](tls_datasets_preprocessor/README.md): Instructions for preprocessing the TLS datasets for use in CHRONOS and R1-Searcher.
*   [`chronos/README.md`](chronos/README.md): Instructions for setting up and running CHRONOS.
*   [`r1_searcher/README.md`](r1_searcher/README.md): Instructions for setting up and running R1-Searcher.

The project utilizes Docker and Modal to create a declarative and reproducible setup for both training and inference.
Dockerfiles (`Dockerfile`, `DockerfileModal`) define the containerized environments. Modal
scripts then act as an orchestration layer, programmatically defining the cloud infrastructure required for each task,
including the specific GPU types, number of instances, and persistent storage volumes for data and models. This makes
the setup in this repository fully reproducible.

## Evaluation outputs

The `data` directory contains the full evaluation outputs (raw model outputs) and ground truth data for all reported
quantitative results in the thesis. These may be evaluated using the `r1_searcher/run_eval_score.py` script, which
calculates ROUGE scores and significance tests.
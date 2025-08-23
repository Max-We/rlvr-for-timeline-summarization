# Project Updates

> Large parts of this readme are written by Gemini 2.5 Pro, but have been checked and edited by the author.

## Modal Integration for Scalable Inference

To facilitate running experiments on powerful cloud GPUs, [Modal](https://modal.com/) is used.

*   **`modal_script.py`**: This script defines the Modal application, specifying the required GPU resources (`A100-80GB`), data volumes, and the main function to execute. It programmatically sets the arguments for the main pipeline and invokes it.
*   **`DockerfileModal`**: A dedicated Dockerfile has been created for Modal environments. It is based on the official vLLM image and prepares the container with all necessary dependencies. The entrypoint is managed by Modal, allowing for flexible execution.

## Local Inference and Retrieval System

The project has been updated to run with a local vLLM-powered model server and a new retrieval-augmented generation (RAG) server.

### Local vLLM Model Server

The application now relies on a locally hosted vLLM server for model inference, which is started and managed within the main script.

*   **`Dockerfile`**: This is used to build the main application container, which includes the vLLM server and all dependencies.
*   **`main.py`**: The `start_model_server` function has been added to launch the vLLM OpenAI-compatible API server as a background process.
*   **`src/model.py`**: The `query_model` function was adapted to use `query_qwen_local`, which directs requests to the local vLLM endpoint (`http://localhost:8000/v1`).

### New Retrieval (RAG) Server

A dedicated RAG server is now used for document retrieval for specific datasets (`t17`, `entities`, `crisis`).

*   **`main.py`**: The `start_rag_server` function launches the retrieval server as a background process. This largely mirrors the implementation in R1-Searcher.
*   **`src/searcher.py`**: The `search` function now includes logic to call `rag_request` when a dataset-specific search is required. This function sends queries to the local RAG server.

## Robust Output Parsing

To handle less consistent JSON outputs from smaller models (e.g., 7B parameters), a more robust parsing mechanism has been introduced.

*   **`src/timeline_generator.py`**: This file now imports and uses `parse_jsons` and `parse_json` from the `llm_output_parser` library. The `post_process` function utilizes these to reliably extract JSON data from the model's text output, improving the pipeline's resilience against formatting errors.

```python
from llm_output_parser import parse_jsons, parse_json
```

# CHRONOS: News Timeline Summarization

![](https://img.shields.io/badge/version-1.0.0-blue)[![Pytorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?e&logo=PyTorch&logoColor=white)](https://pytorch.org/)[![arxiv badge](https://img.shields.io/badge/arxiv-2501.00888-red)](https://arxiv.org/abs/)

📑 **Paper:** https://arxiv.org/abs/2501.00888

🌏 **Chinese Web Demo:** https://modelscope.cn/studios/vickywu1022/CHRONOS

<img src="img/demo.gif" alt="demo" style="zoom:50%;" />

## 🚀Overview

- We propose CHRONOS, a novel **retrieval-based** approach to Timeline Summarization (TLS) by **iteratively posing questions** about the topic and the retrieved documents to generate chronological summaries.
- We construct an **up-to-date dataset for open- domain TLS**, which surpasses existing public datasets in terms of both size and the duration of timelines.
- Experiments demonstrate that our method is effective on open-domain TLS and achieves comparable results with state-of-the-art methods of closed-domain TLS, with significant improvements in **efficiency and scalability**.

![overview](img/overview.png)



## ⚗️ OPEN-TLS Dataset

We release our Open-TLS dataset for open-domain Timeline Summarization. 

The target news query is presented in `news_keywords.py` and the ground truth timeline is presented in `data/open/{NEWS_KEYWORD}/timelines.jsonl` following the below format:

```json
[["YYY-MM-DDT00:00:00", ["", "", ""]]]
```

Statistics of Open-TLS are:![open](img/open.png)



## 🛠 Running CHRONOS

### Step 1. Dependencies

```bash
pip install -r requirements.txt
```

### Step 2. Exampled Questions Generation

The second step is to construct a topic-questions example pool for datasets in `data/`.

```python
python question_exampler.py
```

Or, you can use our provided `data/question_examples.json`, which contains examples for the *Crisis, T17 and Open-TLS* datasets.

### Step 3. Running CHRONOS

We have released the code of CHRONOS to complete open-domain Timeline Summarization task. You may also refer to our [modelscope repo](https://modelscope.cn/studios/vickywu1022/CHRONOS/file/view/master?fileName=app.py&status=1) to build an app with `streamlit`.

#### Replacing Keys
Before running, please replace the placeholder with your own API keys in `src/model.py` to call either Qwen or GPT models.

```python
DASHSCOPE_API_KEY = "YOUR_API_KEY"
OPENAI_API_KEY = "YOUR_API_KEY"
```

Please also replace it with your own BING Web Search API key in `src/searcher.py` to search news from the Internet. 

```python
BING_SEARCH_KEY = "YOUR_API_KEY"
```

If you want the CHRONOS to use the full page instead of only the snippet, please replace your own JINA key in `src/reader.py`.

```python
JINA_API_KEY = "YOUR_API_KEY"
```

#### Running Script

To experiment with the Open-TLS dataset, run:

```python
python main.py \
      --model_name "$model" \
      --max_round "$round" \
      --dataset open \
      --output "$output_dir" \
      --question_exs
```

where `"$round"` is the maximum self-questioning round and `"$output_dir"` sets the output directory containing: (1) retrieved news, (2) generated timelines and (3) evaluation scores.

## 📝 Citation

```bigquery
@article{wu2025unfoldingheadlineiterativeselfquestioning,
      title={Unfolding the Headline: Iterative Self-Questioning for News Retrieval and Timeline Summarization}, 
      author={Weiqi Wu and Shen Huang and Yong Jiang and Pengjun Xie and Fei Huang and Hai Zhao},
      year={2025},
      eprint={2501.00888},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2501.00888}, 
}
```

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=Alibaba-NLP/CHRONOS&type=Date)](https://star-history.com/#Alibaba-NLP/CHRONOS&Date)

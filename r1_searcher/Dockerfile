FROM nvcr.io/nvidia/pytorch:24.07-py3

WORKDIR /app

RUN set -eux && \
    apt-get update && \
    apt-get install -y gosu && \
    rm -rf /var/lib/apt/lists/* && \
    gosu nobody true

RUN apt-get update && apt-get -y install sudo
RUN sudo su -

RUN DEBIAN_FRONTEND=noninteractive apt install -y tzdata

RUN apt-get -y install build-essential git python3-dev python3-pip libopenexr-dev libxi-dev libglfw3-dev libglew-dev libomp-dev libxinerama-dev libxcursor-dev gdb
RUN pip uninstall xgboost transformer_engine flash_attn -y
RUN pip install vllm==0.6.5

# R1-Searcher specific dependencies
RUN pip install \
    packaging \
    ninja \
    flash-attn --no-build-isolation \
    deepspeed \
    accelerate \
    datasets

RUN pip install tilse \
    llm-output-parser==0.3.0 \
    flask \
    faiss-cpu \
    FlagEmbedding \
    ujson

# Copy the entire current directory to /app in the container
COPY ./OpenRLHF-RAG ./OpenRLHF-RAG
RUN pip install openrlhf ./OpenRLHF-RAG

# Copy the rest of the application code
COPY . .

# Python unbuffered output
ENV PYTHONUNBUFFERED=1
RUN chmod a+x docker-entrypoint.sh

#ENTRYPOINT ["/app/docker-entrypoint.sh"]
#ENTRYPOINT ["python", "/app/run_normal.py"]
#ENTRYPOINT []

import os
import json
import time
from tqdm import tqdm
import copy
import argparse
import subprocess
import threading
import requests
import logging

from src.searcher import search
from src.reader import read_pages

from config import DATA_DIR, HOST, PORT_RAG, PORT_LLM
from src.rewriter import rewrite_query
from src.questioner import ask_news_question
from src.timeline_generator import generate_timeline

from tilse.data.timelines import Timeline as TilseTimeline
from tilse.data.timelines import GroundTruth as TilseGroundTruth
from datetime import datetime
from evaluation import evaluate_dates

from news_keywords import TARGET_KEYWORDS


def save_json(data, file_path):
    with open(file_path, 'w') as file:
        json.dump(data, file, indent=2, ensure_ascii=False)



def generate(input_text, model, search_engine='bing', n_max_query=6, n_max_doc=30, freshness='', output_dir='.'):
    news_timeline_all = {}
    if search_engine != 'bing':
        doc_list_all = search([input_text + ' timeline'], n_max_doc, search_engine)
    else:
        doc_list_all = search([input_text], n_max_doc, search_engine, freshness)
        print(n_max_doc,len(doc_list_all))

    if search_engine == 'bing':
        doc_list_all = read_pages(doc_list_all)

    for _ in range(5):
        question_list = []
        while question_list == []:
            question_list = ask_news_question(model=model, news=input_text, docs=doc_list_all, questions=question_list)  # question-based news background decomposition

        for question in question_list:
            queries = []
            # print(question)
            while queries == []:
                queries = rewrite_query(question, n_max_query, model=model)
                # if queries:
                    # print(queries)

            if search_engine != 'bing':
                doc_list = search(queries, n_max_doc*2, search_engine)
            else:
                doc_list = search(queries, n_max_doc*2, search_engine, freshness)
            doc_list_curr_iter = []
            for d in doc_list:
                if d not in doc_list_all:
                    doc_list_curr_iter.append(d)

            if len(doc_list_curr_iter) == 0:
                continue
            tic = time.time()
            if search_engine == 'bing':
                doc_list_curr_iter = read_pages(doc_list_curr_iter[:6])
            print(len(doc_list), len(doc_list_all), len(doc_list_curr_iter), time.time() - tic)
            if len(doc_list_curr_iter) == 0:
                continue


            news_timeline = []
            gen_cnt = 0
            tic = time.time()
            while not news_timeline:
                news_timeline = generate_timeline(model=model, news=input_text, docs=doc_list_curr_iter[:6])    # generate timeline
                # print(news_timeline)
                if not news_timeline:
                    time.sleep(5)
                    gen_cnt += 1
                    print("Generating times: ", gen_cnt)
                if gen_cnt > 10:
                    break
            news_timeline_all[question] = news_timeline

    questions_dir = os.path.join(output_dir, 'questions')
    if not os.path.exists(questions_dir):
        os.makedirs(questions_dir)
    save_json(news_timeline_all, os.path.join(questions_dir, f"{input_text.replace(' ', '_').replace('/', '')}.json"))
    return news_timeline_all



def evaluate(dataset, model='gpt-4o', output_dir='.'):
    results = {}
    for keyword, query, index in tqdm(TARGET_KEYWORDS[dataset][:3] + TARGET_KEYWORDS[dataset][6:]):
        with open(f'{DATA_DIR}/{dataset}/{keyword}/timelines.jsonl', 'r') as f:
            gt_timelines = []
            for tl in f:
                tl = eval(tl.strip('\n'))
                if tl:
                    gt = {}
                    for ts, event in tl:
                        ts = ts.split(' ')[0]
                        if ts.count('-') == 2:
                            ts = datetime.strptime(ts, '%Y-%m-%d').date()
                        elif ts.count('-') == 1:
                            ts = datetime.strptime(ts, '%Y-%m').date()
                        else:
                            ts = datetime.strptime(ts, '%Y').date()
                        gt[ts] = event
                    gt_timelines.append(gt)
        # Evaluate summarization
        ground_truth = TilseGroundTruth([TilseTimeline(g) for g in gt_timelines])

        if 'open' not in dataset:
            predicts = generate(query, model, search_engine=f"{dataset} {keyword}", output_dir=output_dir)
        else:
            predicts = generate(query, model, freshness=keyword.split('_')[-1].replace('.', '-'), output_dir=output_dir)

        selections = []
        pred_timeline_all = {}
        best_f1 = 0
        best_timeline = {}
        for _ in range(5):
            best_question_tl = ('', '')
            for question, tls in predicts.items():
                pred_timeline = copy.deepcopy(pred_timeline_all)
                if question in selections:
                    continue
                for tl in tls:
                    try:
                        ts, event = tl['start'], tl['summary']
                        if ts.count('-') == 2:
                            ts = datetime.strptime(ts, '%Y-%m-%d').date()
                        elif ts.count('-') == 1:
                            ts = datetime.strptime(ts, '%Y-%m').date()
                        else:
                            ts = datetime.strptime(ts, '%Y').date()
                        if ts not in pred_timeline:
                            pred_timeline[ts] = [event]
                        else:
                            pred_timeline[ts].append(event)
                    except: # wrong timestamp format, discard it
                        pass
                try:
                    date_scores = evaluate_dates(TilseTimeline(pred_timeline), ground_truth)['f_score']
                except:
                    date_scores = 0

                if date_scores > best_f1:
                    best_question_tl = (tls, question)
                    best_timeline = copy.deepcopy(pred_timeline)
                    best_f1 = date_scores

            pred_timeline_all = copy.deepcopy(best_timeline)
            if best_question_tl[1]:
                selections.append(best_question_tl[1])

        results[query] = selections
        print(selections, best_f1)

    return results


def _stream_reader(stream, stream_name):
    for line in iter(stream.readline, ''):
        print(f"[{stream_name}]: {line.strip()}")
    stream.close()


def start_server(command, readiness_check_fn, process_name, max_wait_seconds=600):
    server_process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding='utf-8'
    )

    stdout_thread = threading.Thread(target=_stream_reader, args=(server_process.stdout, f"{process_name.lower()}_stdout"))
    stderr_thread = threading.Thread(target=_stream_reader, args=(server_process.stderr, f"{process_name.lower()}_stderr"))
    stdout_thread.start()
    stderr_thread.start()

    print(f"{process_name} process started with PID: {server_process.pid}")

    print(f"Waiting for the {process_name} to be ready...")
    start_time = time.time()

    while time.time() - start_time < max_wait_seconds:
        if server_process.poll() is not None:
            raise RuntimeError(f"{process_name} process exited unexpectedly with code {server_process.returncode}.")

        try:
            if readiness_check_fn():
                print(f"--- {process_name} is ready and accepting requests. ---")
                return server_process, stdout_thread, stderr_thread
        except requests.ConnectionError:
            time.sleep(5)
        except requests.Timeout:
            print("Connection timed out. Retrying...")

    raise RuntimeError(f"{process_name} failed to start within the allotted time.")


def start_model_server(model_name):
    command = [
        'python3', '-m', 'vllm.entrypoints.openai.api_server',
        '--model', model_name,
        '--host', HOST,
        '--port', str(PORT_LLM),
    ]
    server_url = f"http://{HOST}:{PORT_LLM}/health"

    def readiness_check():
        response = requests.get(server_url, timeout=5)
        return response.status_code == 200

    return start_server(command, readiness_check, "Model Server", max_wait_seconds=1000)


def start_rag_server(dataset):
    command = [
        'python3', '-m', 'rag_server',
        '--dataset', dataset,
    ]
    server_url = f"http://{HOST}:{PORT_RAG}/queries"

    def readiness_check():
        response = requests.post(server_url, json={"queries": ["test"]}, timeout=5)
        return response.status_code == 400 or response.status_code == 200

    return start_server(command, readiness_check, "RAG Server")


def cleanup_process(process, stdout_thread, stderr_thread, process_name):
    if process and process.poll() is None:
        print(f"--- Shutting down {process_name} (PID: {process.pid}) ---")
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            print(f"{process_name} did not terminate gracefully. Forcing shutdown.")
            process.kill()
        print(f"--- {process_name} shut down. ---")

    if stdout_thread and stdout_thread.is_alive():
        stdout_thread.join()
    if stderr_thread and stderr_thread.is_alive():
        stderr_thread.join()
    print(f"--- {process_name} stream reader threads closed. ---")


def main(args):
    output_dir = getattr(args, 'output_dir', '.')
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print("Starting servers...")
    rag_server_process, rag_stdout_thread, rag_stderr_thread = None, None, None
    vllm_server_process, vllm_stdout_thread, vllm_stderr_thread = None, None, None
    try:
        rag_server_process, rag_stdout_thread, rag_stderr_thread = start_rag_server(args.dataset)
        vllm_server_process, vllm_stdout_thread, vllm_stderr_thread = start_model_server(args.model_name)

        examples = {}
        print(f"Evaluating dataset: {args.dataset}")
        exs = evaluate(args.dataset, model=args.model_name, output_dir=output_dir)
        for topic, questions in exs.items():
            key = topic
            cnt = 1
            while key in examples:
                key = f"{topic}{cnt}"
                cnt += 1
            examples[key] = questions

        save_json(examples, os.path.join(output_dir, 'question_examples.json'))

    except Exception as e:
        logging.error(f"An error occurred: {e}", exc_info=True)
    finally:
        cleanup_process(rag_server_process, rag_stdout_thread, rag_stderr_thread, "RAG Server")
        cleanup_process(vllm_server_process, vllm_stdout_thread, vllm_stderr_thread, "vLLM Server")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='qwen2.5-72b-instruct', help='Model')
    parser.add_argument('--dataset', type=str, choices=['open', 'crisis', 't17', 'entities'], default='open',
                        help='Dataset used for RAG server')
    parser.add_argument('--output_dir', type=str, default='.', help='Output directory')
    args = parser.parse_args()
    main(args)

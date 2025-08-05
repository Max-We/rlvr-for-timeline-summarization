import os
import argparse
import torch.distributed as dist
import json
from vllm import LLM, SamplingParams
from datasets import Dataset
from transformers import AutoTokenizer
import torch.multiprocessing as mp
import sys
import os
import re
from datasets import load_dataset
import http.client
import json
import copy
from tqdm import tqdm
import multiprocessing
from time import sleep
import requests
from collections import defaultdict
import random
import requests
import time

# CUDA_VISIBLE_DEVICES=5



import re
from time import sleep
import requests
import json
import multiprocessing
from collections import defaultdict
from tqdm import tqdm



def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", type=str, default="")
    parser.add_argument("--start_sample", type=int, default=-1)
    parser.add_argument("--end_sample", type=int, default=100000)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--src_file", type=str, default="None")
    parser.add_argument("--gpu_id", type=str, default="0")
    parser.add_argument("--model_path", type=str, default="None")
    parser.add_argument("--gpu_memory_rate", type=float, default=0.95)
    parser.add_argument("--port", type=str, default="None")
    parser.add_argument("--temp", type=float, default=0.0)
    parser.add_argument("--prompt_type", type=str, default="None")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--num_max_retrieve", type=int, default=9)
    parser.add_argument("--prompt_n", type=int, default=5)
    return parser.parse_args()

def process_text(examples,tokenizer,type=None):
    question = examples["question"]
    tl_len = examples["tl_len"]

    kw_map = {
        'spill': 'bp oil spill',
        'egyptian': 'egyptian crisis',
        'financial': 'financial economic crisis',
        'swine': 'h1n1 swine flu',
        'earthquake': 'haiti earthquake',
        'iraqi': 'iraq war',
        'libyan': 'libyan crisis',
        'michael': 'michael jackson death',
        'syrian': 'syrian crisis',
        'yemen': 'yemen crisis'
    }
    formatted_question = kw_map.get(question, question) # for t17, crisis, not used for entities, mirrors implementation of CHRONOS
    n = 5

#     prompt = f"""The User provides a topic, and the assistant generates a timeline for it.
# Given a topic, the assistant should generate a timeline about it by first thinking about the reasoning process and then providing the final answer.
# The assistant has access to a news database containing news articles with content and publication dates. The assistant should use this news database extensively to search for relevant information about the topic, focusing on events that occurred up to 2018 (no later than 2018).
# The assistant outputs the answer directly in the following format, as a list with k={tl_len} items: [{{"start": <date|format as "YYYY-MM-DD", cannot be empty, must include specific year, month, and day>, "summary": "<event description|no quotes allowed>"}}, ...] ## example with k=1 entry: [{{"start": "2013-02-02", "summary": "An event happens."}}]
# The output format of reasoning process and final timeline answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., "<think> reasoning process here </think>\n\n<answer> final answer here </answer>".
# During the thinking process, the Assistant should perform extensive searching of the news database for background knowledge. Use the search function multiple times (at least n={n} times) with the format of "<|begin_of_query|> search query (only list keywords, such as **"keyword_1 keyword_2 ..."**)<|end_of_query|>". **A query must involve only a single triple**.
# The search system will provide the Assistant with news articles from the database with the format of "<|begin_of_documents|> ...news articles with publication dates and content... <|end_of_documents|>".
# The timeline should be constructed exclusively from the events and dates found in the retrieved news articles. Use the publication dates and content from the news articles to generate the timeline to be as accurate as possible, focusing only on events up to 2018.
# The thinking process **should not** contain a timeline answer, **only the final answer** should contain the timeline answer The timeline should reflect events as reported in the news articles from the database..
#
# User:{formatted_question}
# Assistant: <think>
# """

    prompt = f"""The User provides a topic, and the assistant generates a timeline for it.
Given a topic, the assistant should generate a timeline about it by first thinking about the reasoning process and then providing the final answer.
The assistant has access to a news database containing news articles with content and publication dates. The assistant should use this news database extensively to search for relevant information about the topic, focusing on events that occurred up to 2018.
The assistant outputs the answer directly in the following format, as a list with k={tl_len} items: [{{"start": <date|format as "YYYY-MM-DD", cannot be empty, must include specific year, month, and day>, "summary": "<event description|no quotes allowed>"}}, ...] ## example with k=1 entry: [{{"start": "2013-02-02", "summary": "An event happens."}}]
The output format of reasoning process and final timeline answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., "<think> reasoning process here </think>\n\n<answer> final answer here </answer>".
During the thinking process, at least n={n} times, **the Assistant should perform searching for background knowledge** with the format of "<|begin_of_query|> search query (only list keywords, such as **"keyword_1 keyword_2 ..."**)<|end_of_query|>". **A query must involve only a single triple**.
The thinking process **should not** contain a timeline answer, **only the final answer** should contain the timeline answer.
Then, the search system will provide the Assistant with the retrieval information with the format of "<|begin_of_documents|> ...search results... <|end_of_documents|>".

User:{formatted_question}
Assistant: <think>"""

    examples["chat_prompt"] = prompt
    return examples

# def process_text(examples,tokenizer,type=None):
#     sys_prompt_with_doc_token='''You are a helpful assistant. Given a question, you should answer it by first thinking about the reasoning process in the mind and then providing the final answer. The output format of reasoning process and final answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., "<think> reasoning process here </think>\n\n<answer> final answer here </answer>". During the thinking process, you can perform searching for uncertain knowledge if necessary with the format of "<|begin_of_query|> search query (only keywords) here <|end_of_query|>". Then, the system will provide the Assistant with helpful information with the format of "<|begin_of_documents|> ...search results... <|end_of_documents|>"'''
#     sys_prompt_wo_doc_token='''You are a helpful assistant. Given a question, you should answer it by first thinking about the reasoning process in the mind and then providing the final answer. The output format of reasoning process and final answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., "<think> reasoning process here </think>\n\n<answer> final answer here </answer>". During the thinking process, you can perform searching for uncertain knowledge if necessary with the format of "<|begin_of_query|> search query (only keywords) here <|end_of_query|>".'''

#     question = examples["question"]
#     messages_chat_v1=[
#             {"role": "system","content":sys_prompt_wo_doc_token},
#             {"role": "user", "content":question}
#         ]
#     chat_prompt = tokenizer.apply_chat_template(
#                     messages_chat_v1,
#                     tokenize=False,
#                     add_generation_prompt=True
#                 )
#     examples["chat_prompt"] = chat_prompt + "<think>"
#     return examples

def main():
    print("=Begin="*10)
    args = parse_args()
    gpu_id = args.gpu_id
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    temp=args.temp
    port=args.port
    type=args.prompt_type
    model_path=args.model_path
    gpu_memory_rate=args.gpu_memory_rate

    data_ori_all = []
    with open(args.src_file, "r") as f:
        data_ori_all = []
        for i, line in enumerate(f):
            if args.start_sample <= i < args.end_sample:
                obj_ori=json.loads(line)
                data_ori_all.append(obj_ori)
            if i >= args.end_sample - 1:
                break

    print("All Data Length: ",len(data_ori_all))
    chunk_size = 20000
    chunk_num = len(data_ori_all) // chunk_size
    if len(data_ori_all) % chunk_size != 0:
        chunk_num += 1
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    llm = LLM(model=model_path, tensor_parallel_size=1, gpu_memory_utilization=gpu_memory_rate, trust_remote_code=True)

    for h in range(chunk_num):
        print("=="*80)
        print("Begin Chunk: ",h,"All: ",chunk_num)
        data_ori = data_ori_all[h*chunk_size:(h+1)*chunk_size]
        data=[]

        for i in range(len(data_ori)):
            for j in range(1):
                data.append(data_ori[i])

        data_keys = data[0].keys()
        data_keys = ["question" , "answer", "domain", "tl_len"]
        ds = Dataset.from_dict({key: [d[key] for d in data] for key in data_keys})
        print(len(ds))
        ds = ds.map(
            process_text,
            num_proc=16,
            fn_kwargs={"tokenizer": tokenizer,"type":type},
        )
        print(ds)

        stop_tokens = ["<|im_end|>", "<|endoftext|>", "<|end_of_query|>", "</answer>"]
        sampling_params = SamplingParams(temperature=temp, top_p=0.95, max_tokens=512, stop=stop_tokens)

        finished_all_list=[]

        continued_answer = copy.deepcopy(data)

        for k in range(16):

            if len(ds) ==0:
                print("请确定是不是真的ok了")
                print(len(ds))
                break

            outputs = llm.generate(ds['chat_prompt'], sampling_params)

            finished_texts = []
            continued_texts = []

            gen_finished_texts = []
            query_list=[]
            domain_list=[]

            for i, output in enumerate(outputs):

                prompt = output.prompt
                answer = continued_answer[i]["answer"]
                quesiton = continued_answer[i]["question"]
                domain = continued_answer[i]["domain"]
                gen_text_store = continued_answer[i]["gen_text_store"]
                stop_reason = output.outputs[0].stop_reason
                generated_text = output.outputs[0].text
                finish_reason = output.outputs[0].finish_reason

                if k == args.num_max_retrieve: #检索次数太多了，直接停掉，就是未完成
                    original_data = {
                            "question":quesiton,
                            "answer": answer,
                            "domain": domain,
                            "generated_text":generated_text,
                            "stop_reason_final": "many_retrieve",
                            "pred_ans": "I don't know."
                        }

                    finished_texts.append(original_data)
                    continue

                if "<answer>" in generated_text and stop_reason=="</answer>":
                    original_data = {
                    "question":quesiton,
                    "answer": answer,
                    "domain": domain,
                    "pred_ans": generated_text.split("<answer>")[-1].split("</answer>")[0],
                    "stop_reason_final": "finished",
                    "gen_text_store": gen_text_store + generated_text + "</answer>",
                }
                    # gen_finished_texts.append(original_data)
                    finished_texts.append(original_data)

                elif "<|begin_of_query|>" in generated_text and stop_reason=="<|end_of_query|>": #这里处理retrieve
                    query = generated_text.split("<|begin_of_query|>")[-1].split("<|end_of_query|>")[0]
                    query = query.replace('"',"").replace("'","").replace("\t"," ").replace("...","")
                    if query:
                        topk = args.topk
                        gen_finished_texts.append(None)
                        query_list.append(query)
                        domain_list.append(domain)

                        original_data = {
                            "chat_prompt":prompt + generated_text.strip(), #+ "<|end_of_query|> "+ "\n\nThe retrieved content are:\n<tool_call>\n"  +  doc_content + "\n</tool_call>\n\n",
                            "answer": answer,
                            "question":quesiton,
                            "domain": domain,
                            "stop_reason": stop_reason,
                            "gen_text_store": gen_text_store + generated_text.strip() #+ "<|end_of_query|> "+ "\n\nThe retrieved content are:\n<tool_call>\n"  +  doc_content + "\n</tool_call>\n\n",
                            }
                        continued_texts.append(original_data)
                    else:
                        original_data = {
                            "question":quesiton,
                            "answer": answer,
                            "domain": domain,
                            "gen_text_store": gen_text_store + generated_text.strip(),
                            "generated_text":generated_text,
                            "stop_reason_final": "query_inst_error",
                            "pred_ans": "I don't know."
                        }
                        finished_texts.append(original_data)

                else:
                    original_data = {
                    "question":quesiton,
                    "answer": answer,
                    "domain": domain,
                    "stop_reason_final": "shot_down",
                    "pred_ans": "I don't know.",
                    "is_truncated": finish_reason == "length",
                    "chat_prompt": prompt + generated_text,
                    "gen_text_store": gen_text_store + generated_text,
                }
                    finished_texts.append(original_data)

            print(query_list)
            print("=="*80)

            assert len(query_list) == len(continued_texts), "Error in len of query_list and continued_texts"
            # url_wiki = "http://0.0.0.0:5003/queries"

            url_wiki = "http://0.0.0.0:"+port+"/queries"
            if len(query_list)!=0:
                response = requests.post(url_wiki, json={"queries": query_list, "k": topk, "domains": domain_list})
                if response.status_code == 200:
                    result = response.json()
                    answers = result["answers"]
                    for i in range(len(answers)):
                        retrieve_docs = answers[i]
                        continued_text_now = copy.deepcopy(continued_texts[i])
                        if len(retrieve_docs)>0:
                            doc_content_list = []
                            for j in range(len(retrieve_docs)):
                                doc_now = re.sub(r'^\d+\s+', '', retrieve_docs[j])
                                doc_content_list.append(f"({j+1}){doc_now}\n")
                            doc_content = ''.join(doc_content_list)

                        else:
                            doc_content = "None"
                        continued_text_now["chat_prompt"] = continued_text_now["chat_prompt"] + "<|end_of_query|>\n\n"+ "<|begin_of_documents|>\n" +  doc_content + "<|end_of_documents|>\n\n"
                        continued_text_now["gen_text_store"] = continued_text_now["gen_text_store"] + "<|end_of_query|>\n\n"+ "<|begin_of_documents|>\n" +  doc_content + "<|end_of_documents|>\n\n"
                        continued_texts[i] = continued_text_now

                else:
                    print("Error in response: the status code is not 200!", response.content)
                    for i in range(len(continued_texts)):
                        current_data = continued_texts[i]  # 临时保存引用
                        original_data = {
                            "question": current_data["question"],
                            "answer": current_data["answer"],
                            "domain": current_data["domain"],
                            "stop_reason_final": "retrieve_error",
                        }
                        continued_texts[i] = copy.deepcopy(original_data)
                    # raise Exception("Error in response: the status code is not 200!")

            finished_all_list.extend(finished_texts)

            # Handle truncated generations
            continuations_needed = [item for item in finished_all_list if item.get("is_truncated", False)]
            if continuations_needed:
                # Remove truncated items from finished list as we'll add them back after continuation
                finished_all_list = [item for item in finished_all_list if not item.get("is_truncated", False)]

                # Prepare continuation prompts
                continuation_prompts = []
                for item in continuations_needed:
                    # Use gen_text_store as the continuation prompt
                    continuation_prompts.append(item["gen_text_store"])

                # Create longer continuation sampling params
                continuation_sampling_params = SamplingParams(
                    temperature=temp,
                    top_p=0.95,
                    max_tokens=2048,  # Generate a longer continuation
                    stop=stop_tokens
                )

                # Generate continuations
                continuation_outputs = llm.generate(continuation_prompts, continuation_sampling_params)

                for i, output in enumerate(continuation_outputs):
                    original_item = continuations_needed[i]
                    newly_generated_text = output.outputs[0].text
                    finish_reason = output.outputs[0].finish_reason
                    stop_reason = output.outputs[0].stop_reason

                    # Combine original text with continuation
                    combined_text = original_item["gen_text_store"] + newly_generated_text
                    original_item["gen_text_store"] = combined_text

                    # Check if we have a complete answer now
                    if "<answer>" in combined_text:
                        if "</answer>" in combined_text or stop_reason == "</answer>":
                            # Complete answer with proper closing tag
                            answer_text = combined_text.split("<answer>")[-1]
                            if "</answer>" in answer_text:
                                answer_text = answer_text.split("</answer>")[0]
                            original_item["pred_ans"] = answer_text
                            original_item["stop_reason_final"] = "finished"
                        else:
                            # Still missing the closing tag
                            original_item["pred_ans"] = combined_text.split("<answer>")[-1]
                            original_item["stop_reason_final"] = "missing_end_tag"
                    else:
                        # No answer tag found even after continuation
                        original_item["pred_ans"] = "I don't know."
                        original_item["stop_reason_final"] = "no_answer_tag_after_continuation"

                    # Clear the truncation flag
                    original_item.pop("is_truncated", None)

                    # Add back to finished list
                    finished_all_list.append(original_item)

            output_file = "/output/result.jsonl"
            if len(continued_texts)==0:
                if len(finished_texts)>0:
                    with open(output_file, "a") as f:
                        for text in finished_texts:
                            f.write(json.dumps(text) + "\n")

                break
            else:
                data_keys_again = continued_texts[0].keys()
                ds = Dataset.from_dict({key: [d[key] for d in continued_texts] for key in data_keys_again})
                continued_answer = copy.deepcopy(continued_texts)
            print("=="*80)
            print("Epoch: ",k,"New_Finished: ",len(finished_texts),"All_Finished ",len(finished_all_list),"Continued: ",len(continued_texts))

            print("Begin Writing Epoch: ",k)

            # print(continued_texts)
            print("=="*80)
            # print(finished_texts)
            if len(finished_texts)>0:
                with open(output_file, "a") as f:
                    for text in finished_texts:
                        f.write(json.dumps(text) + "\n")

    if dist.is_initialized():
            dist.destroy_process_group()
if __name__ == "__main__":
    # mp.set_start_method("spawn", force=True)
    main()

# python /opt/aps/workdir/sht-RAG_RL/eval/gen_ckpt_solution_base.py --src_file /opt/aps/workdir/sht-RAG_RL/eval/datasets/hotpotqa.jsonl --model_path /opt/aps/workdir/sht-RAG_RL/results/ckpts/qwen2.5-7B-base-rm3-sft-data-2-grpo-dataset_hpqa-len_29000-tbs_64-rbs_16-sample_16-kl_0.0001-warmup_0.0-ep_10000-plr_2e-6-temp1.0-30k/ckpt --gpu_id 0

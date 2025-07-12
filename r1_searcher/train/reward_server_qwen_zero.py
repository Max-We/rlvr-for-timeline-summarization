import argparse
import re
import json
from datetime import datetime

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import datasets
import random
from openrlhf.utils.logging_utils import init_logger
from tqdm import tqdm
from transformers import AutoTokenizer
# from symeval import EvaluatorMathBatch
import sys
import ujson as json
import re
import string
from collections import Counter
import pickle
from tilse.data.timelines import Timeline as TilseTimeline
from tilse.data.timelines import GroundTruth as TilseGroundTruth
from tilse.evaluation import rouge
from llm_output_parser import parse_jsons, parse_json

logger = init_logger(__name__)

# def normalize_answer(s):
#     def remove_articles(text):
#         return re.sub(r"\b(a|an|the)\b", " ", text)
#
#     def white_space_fix(text):
#         return " ".join(text.split())
#
#     def remove_punc(text):
#         exclude = set(string.punctuation + "".join(["‘", "’", "´", "`"]))
#         return "".join(ch if ch not in exclude else " " for ch in text)
#
#     def lower(text):
#         return text.lower()
#
#     def replace_underscore(text):
#         return text.replace("_", " ")
#
#     return white_space_fix(remove_articles(remove_punc(lower(replace_underscore(s)))))


# def bool_mapping(s):
#     if s == "True":
#         return "yes"
#     elif s == "False":
#         return "no"
#     else:
#         return s

# def exact_match_score(prediction, ground_truth):
#     return normalize_answer(bool_mapping(prediction)) == normalize_answer(
#         bool_mapping(ground_truth)
#     )
#
# def cover_exact_match_score_1(prediction, ground_truth):
#
#     pre_list = normalize_answer(bool_mapping(prediction)).split(" ")
#     ground_list = normalize_answer(bool_mapping(ground_truth)).split(" ")
#
#     # 不考虑顺序和连续
#     return all(ground in pre_list for ground in ground_list)
#
# def f1_score(prediction, ground_truth):
#     normalized_prediction = normalize_answer(bool_mapping(prediction))
#     normalized_ground_truth = normalize_answer(bool_mapping(ground_truth))
#
#     ZERO_METRIC = (0, 0, 0)
#
#     if (
#         normalized_prediction in ["yes", "no", "noanswer"]
#         and normalized_prediction != normalized_ground_truth
#     ):
#         return ZERO_METRIC
#     if (
#         normalized_ground_truth in ["yes", "no", "noanswer"]
#         and normalized_prediction != normalized_ground_truth
#     ):
#         return ZERO_METRIC
#
#     prediction_tokens = normalized_prediction.split()
#     ground_truth_tokens = normalized_ground_truth.split()
#     common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
#     num_same = sum(common.values())
#     if num_same == 0:
#         return ZERO_METRIC
#     precision = 1.0 * num_same / len(prediction_tokens)
#     recall = 1.0 * num_same / len(ground_truth_tokens)
#     f1 = (2 * precision * recall) / (precision + recall)
#     return f1, precision, recall
#
#
# def normalize_text(text):
#     text = re.sub("[,.:\"'\[\]\-=\+\\|!@#$%^&*();<>?/！￥…（）—\{\}：”“《》？]", " ", text.lower())
#     text = re.sub("import\s[a-zA-Z\.]+(\sas\s[a-zA-Z\.]+)\n", " ", text)
#     text = re.sub("\s+", " ", text)
#     return text.strip()

def strip_sequence(text, pad_token, eos_token):
    pad_token_escaped = re.escape(pad_token)
    eos_token_escaped = re.escape(eos_token)

    pattern = f"^({eos_token_escaped}|{pad_token_escaped})+"
    text = re.sub(pattern, "", text)

    pattern = f"({eos_token_escaped}|{pad_token_escaped})+$"
    text = re.sub(pattern, "", text)
    return text

def extract_answer_math(s):
    return s.split("<answer>")[-1].split("</answer>")[0].strip()


class MathRuleProxy:
    def __init__(self, args):
        self.eval_data_dict = self.get_answer_timelines(args.data_path)
        print(len(self.eval_data_dict))
        self.evaluator = rouge.TimelineRougeEvaluator(measures=["rouge_1", "rouge_2"])
        self.tokenizer = AutoTokenizer.from_pretrained(args.reward_pretrain, trust_remote_code=True, use_fast=True)
        self.log_file = args.log_file
        self.avg_length_dict = []
        self.cnt = 0
        self.avg_len = 5000
        self.key_words = [
            "wait",
            "double check",
            "what",
            "how",
            "why",
            "alternatively",
            "think",
            "rethink",
            "?",
            "change",
            "try",
            "check",
        ]

    def get_answer_timelines(self, eval_dataset):
        with open(eval_dataset, 'r') as f:
            timeline_map = {}
            for entry in f:
                entry = eval(entry.strip('\n'))
                domain = entry["question"]
                tl = entry["answer"]
                if tl:
                    gt = {}
                    for ts, event in eval(tl): # careful: this requires your training data to be in correct json format!
                        ts = ts.replace(' ', '')
                        if "T" not in ts:  # entities
                            ts = datetime.strptime(ts, '%Y-%m-%d%H:%M:%S')
                        elif ts.count('-') == 2:
                            ts = datetime.strptime(ts, '%Y-%m-%dT00:00:00').date()
                        elif ts.count('-') == 1:
                            ts = datetime.strptime(ts, '%Y-%mT00:00:00').date()
                        else:
                            ts = datetime.strptime(ts, '%YT00:00:00').date()
                        gt[ts] = event
                    # Assumption: 1 timeline per domain
                    timeline_map[domain] = TilseGroundTruth([TilseTimeline(gt)])
        return timeline_map

    def get_qa(self, query):
        remove_prefix = " ".join(query.split("\n\nUser:")[1:])
        question = remove_prefix.split("\nAssistant: <think>")[0].strip()
        solution = query.split("\nAssistant: <think>")[-1].strip()
        return question, solution

    def get_query_answer(self, query):
        # query = normalize_text(query) # this is bad because it removes domain-specific signs in tls
        return self.eval_data_dict[query]

    def post_process_llm(self, output):
        """Processes the direct LLM output -> json"""
        try:
            try:
                result = parse_json(output)
                assert isinstance(result, list) == True
            except:
                result = parse_jsons(output)
                assert isinstance(result, list) == True
            output = result
        except Exception as e:
            print("Postprocessing failed", e)
            print("Original content", output)
            return ""

        return output

    def post_process_json(self, json_output):
        """Processes the json output from LLM to a timeline dictionary"""
        pred_timeline = {}
        for tl in json_output:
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
            except:  # wrong timestamp format, discard it
                pass

        return pred_timeline

    def get_query_pred(self, query):
        tl_string = extract_answer_math(query)
        tl_json = self.post_process_llm(tl_string)
        tl_dict = self.post_process_json(tl_json)
        tl = TilseTimeline(tl_dict)
        return tl

    def get_reward(self, queries):
        preds = []
        answers = []
        questions = []
        solutions = []
        finished_lst = []
        for i in range(len(queries)):
            queries[i] = (
                strip_sequence(queries[i], self.tokenizer.pad_token, self.tokenizer.eos_token)
                + self.tokenizer.eos_token
            )
            print(queries[i])
            question, solution = self.get_qa(queries[i])
            preds.append(self.get_query_pred(solution))
            answers.append(self.get_query_answer(question))

            questions.append(question)
            solutions.append(solution)
        logger.info(f"queries[0]: {queries[0]}")

        scores = []
        for t in range(len(queries)):
            if len(preds[t]) == 0:
                reward_score = 0.0
            else:
                rogue_scores =  self.evaluator.evaluate_align_date_costs(preds[t], answers[t])
                reward_score = rogue_scores['rouge_1']['f_score']
            scores.append(float(reward_score))

        length_scores = []
        pattern_scores = []
        for i, query in enumerate(queries):
            self.cnt = self.cnt + 1
            if "<answer>" not in solutions[i] or "</answer>" not in solutions[i]:
                scores[i] = 0.0
                finished_lst.append("0")
            else:
                finished_lst.append("1")

            format_punishment=False
            count_1 = solutions[i].count("<|begin_of_documents|>\n")
            count_2 = solutions[i].count("<|end_of_documents|>\n\n")
            count_3 = solutions[i].count("<|begin_of_query|>")
            count_4 = solutions[i].count("<|end_of_query|>")
            count_5 = solutions[i].count("<|begin_of_documents|>")
            count_6 = solutions[i].count("<|end_of_documents|>")
            count_7 = solutions[i].count("<|begin_of_documents|>\n(1)")

            # Todo: check if punishing json formatting in answer is necessary
            # if len(preds[i]) == 0: # no prediction / error in the parsing
            #     format_punishment = True

            if count_1 == count_2 == count_3 == count_4 == count_5 == count_6 == count_7:
                pass
            else:
                format_punishment=True

            count_assiatant_1 = solutions[i].count("Assistant")
            count_assiatant_2 = solutions[i].count("assistant")
            if count_assiatant_1 == count_assiatant_2 ==0:
                pass
            else:
                format_punishment=True

            count_think_1 = solutions[i].count("<think>")
            count_think_2 = solutions[i].count("</think>")
            if count_think_1 ==0 and count_think_2==1:
                pass
            else:
                format_punishment=True

            count_answer_1 = solutions[i].count("<answer>")
            count_answer_2 = solutions[i].count("</answer>")
            if count_answer_1 == count_answer_2==1:
                pass
            else:
                format_punishment=True

            answer_text = solutions[i].split("<answer>")[-1].split("</answer>")[0].strip()
            if "begin_of_query" not in answer_text and "begin_of_documents" not in answer_text:
                pass
            else:
                format_punishment=True

            answer_len=len(answer_text.split())
            if answer_len > 10:
                format_punishment=True

            modified_solution = re.sub(r'<\|begin_of_documents\|>.*?<\|end_of_documents\|>', '', solutions[i], flags=re.DOTALL)
            have_chinese = any('\u4e00' <= char <= '\u9fff' for char in modified_solution)
            if have_chinese:
                format_punishment=True


            if format_punishment==True:
                scores[i] = scores[i]-2

        if self.log_file:
            with open(self.log_file, "a", encoding="utf-8") as f:
                for q, a, s, f_f in zip(
                    questions,
                    solutions,
                    scores,
                    finished_lst,
                ):
                    record = {
                        "question": q,
                        "solution": a,
                        "score": s,
                        "finished": f_f,
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

        return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Reward Model
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--reward_pretrain", type=str, default=None, help="HF model name or path")
    parser.add_argument("--port", type=int, default=5001, help="Port number for the server")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="IP for the server")
    parser.add_argument("--log_file", type=str, default=None, help="Path to JSONL log file")

    args = parser.parse_args()

    # server
    reward_model = MathRuleProxy(args)
    app = FastAPI()

    @app.post("/get_reward")
    async def get_reward(request: Request):
        data = await request.json()
        # print("sht-debug-"*30)
        # print(data)
        # print("sht-debug-"*30)
        queries = data.get("query")
        # print(queries)
        # print("sht-debug-"*30)
        rewards = reward_model.get_reward(queries)
        result = {"rewards": rewards}
        logger.info(f"Sent JSON: {result}")
        return JSONResponse(result)

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


# python /home/songhuatong/OpenRLHF/openrlhf/cli/server_rm_rag.py --data_path /home/songhuatong/OpenRLHF/data/hotpotqa_rollout_10 --reward_pretrain /home/songhuatong/Qwen2.5-1.5B-Instruct --log_file /home/songhuatong/RAG_RL/rewards/sampling.jsonl --port 1278 --host 127.0.0.1
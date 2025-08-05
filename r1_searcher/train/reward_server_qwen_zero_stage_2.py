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
        self.evaluator = rouge.TimelineRougeEvaluator(measures=["rouge_1"], rouge_computation="reimpl")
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
                            ts = datetime.strptime(ts, '%Y-%m-%d%H:%M:%S').date()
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

    def evaluate_dates(self, pred, ground_truth):
        pred_dates = pred.get_dates()
        ref_dates = ground_truth.get_dates()
        shared = pred_dates.intersection(ref_dates)
        n_shared = len(shared)
        n_pred = len(pred_dates)
        n_ref = len(ref_dates)
        prec = n_shared / n_pred
        rec = n_shared / n_ref
        if prec + rec == 0:
            f_score = 0
        else:
            f_score = 2 * prec * rec / (prec + rec)
        return {
            'precision': prec,
            'recall': rec,
            'f_score': f_score,
        }

    def calc_query_diversity(self, solution):
        def extract_queries(text):
            return re.findall(r"<\|begin_of_query\|>(.*?)<\|end_of_query\|>", text or "", re.DOTALL)

        def jaccard_sim(a, b):
            a_set, b_set = set(a.split()), set(b.split())
            return len(a_set & b_set) / len(a_set | b_set) if (a_set | b_set) else 1.0

        def average_similarity_jaccard(queries):
            if len(queries) <= 1:
                return 1.0
            total_sim, count = 0.0, 0
            for i in range(len(queries)):
                for j in range(i + 1, len(queries)):
                    total_sim += jaccard_sim(queries[i], queries[j])
                    count += 1
            return total_sim / count if count else 1.0

        queries = extract_queries(solution)
        similarity = average_similarity_jaccard(queries)
        return 1.0 - similarity  # diversity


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
                # align_score =  self.evaluator.evaluate_align_date_costs(preds[t], answers[t])
                # concat_score =  self.evaluator.evaluate_concat(preds[t], answers[t])
                # date_score = self.evaluate_dates(preds[t], answers[t])
                # align_date_score = self.evaluator.evaluate_align_date_costs(preds[t], answers[t])
                align_date_score = self.evaluator.evaluate_align_date_content_costs_many_to_one(preds[t], answers[t])
                # reward_score = date_score["f_score"]
                # reward_score = (concat_score['rouge_1']['f_score'] + date_score['f_score']) / 1.0
                reward_score = align_date_score['rouge_1']['f_score'] * 50.0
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

            # format punishing is output tl is not json
            if len(preds[i]) == 0: # no prediction / error in the parsing
                format_punishment = True

            if count_1 == count_2 == count_3 == count_4 == count_5 == count_6 == count_7:
                if count_1 == count_2 == count_3 == count_4 == count_5 == count_6 == count_7 < 5:
                # if count_1 == count_2 == count_3 == count_4 == count_5 == count_6 == count_7 == 0:
                    scores[i] = 0.0 # overall zero-answer-reward if no search was conducted
                else:
                    # if enough queries: also evaluate their diversity
                    diversity = self.calc_query_diversity(solutions[i])
                    if diversity < 0.2:
                        # if low diversity, it counts as 1 query -> no reward
                        scores[i] = 0.0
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

            modified_solution = re.sub(r'<\|begin_of_documents\|>.*?<\|end_of_documents\|>', '', solutions[i], flags=re.DOTALL)
            have_chinese = any('\u4e00' <= char <= '\u9fff' for char in modified_solution)
            if have_chinese:
                format_punishment=True


            if format_punishment==True:
                scores[i] = -2.0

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
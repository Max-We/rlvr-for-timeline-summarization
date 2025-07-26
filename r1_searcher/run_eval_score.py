import json
from collections import defaultdict
from datetime import datetime
from pprint import pprint

from llm_output_parser import parse_jsons, parse_json
from tilse.data.timelines import GroundTruth as TilseGroundTruth
from tilse.data.timelines import Timeline as TilseTimeline
from tilse.evaluation import rouge


def get_answer_timelines(eval_dataset):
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

def post_process_llm(output):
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

def post_process_json(json_output):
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

if __name__ == "__main__":
    ground_truth_jsonl = "/home/mw/Downloads/eval_dir/entities.jsonl"
    model_output_jsonl = "/home/mw/Downloads/eval_dir/a.jsonl"

    ground_truth_timelines = get_answer_timelines(ground_truth_jsonl)
    evaluator = rouge.TimelineRougeEvaluator(measures=["rouge_1"], rouge_computation="reimpl")

    scores = defaultdict(float)
    counters = defaultdict(int)
    counters_invalid = defaultdict(int)
    counter_invalid_reasons = defaultdict(int)
    counter = 0
    with open(model_output_jsonl, "r", encoding='utf-8') as f:
        print("Processing entry...")
        for entry in f:
            counter += 1
            item = json.loads(entry.strip('\n'))
            answer = item["pred_ans"]
            domain = item["question"]

            tl_json = post_process_llm(answer)
            tl_dict = post_process_json(tl_json)
            tl = TilseTimeline(tl_dict)

            if not tl or item["stop_reason_final"] != "finished":
                counter_invalid_reasons[item["stop_reason_final"]] += 1
                counters_invalid[domain] += 1
                continue

            rogue_scores = evaluator.evaluate_align_date_costs(tl, ground_truth_timelines[domain])
            scores[domain] += rogue_scores['rouge_1']['f_score']
            counters[domain] += 1

    # average scores
    for domain in scores:
        scores[domain] /= counters[domain]

    # total average
    print("Scores per domain:")
    pprint(scores)
    print("Counters (valid timelines):")
    pprint(counters)
    print("Counters (invalid timelines):")
    pprint(counters_invalid)
    print("Counters (invalid reasons):")
    pprint(counter_invalid_reasons)

    # total num invalid / valid
    total_invalid = sum(counters_invalid.values())
    total_valid = sum(counters.values())
    print(f"Total valid timelines: {total_valid}, Total invalid timelines: {total_invalid}")
    total_average = sum(scores.values()) / len(scores) if scores else 0.0
    print(f"Total average score: {total_average:.4f}")

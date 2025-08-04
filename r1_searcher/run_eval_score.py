import json
import math
from collections import defaultdict
from datetime import datetime
from pprint import pprint
import matplotlib.pyplot as plt
import numpy as np

from llm_output_parser import parse_jsons, parse_json
from tilse.data.timelines import GroundTruth as TilseGroundTruth
from tilse.data.timelines import Timeline as TilseTimeline
from tilse.evaluation import rouge

def get_answer_timelines(eval_dataset):
    with open(eval_dataset, 'r') as f:
        domain_timelines = defaultdict(list)  # Changed: collect multiple timelines per domain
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
                domain_timelines[domain].append(TilseTimeline(gt))

        timeline_map = {}
        for domain, timelines in domain_timelines.items():
            timeline_map[domain] = TilseGroundTruth(timelines)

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

def evaluate_dates(pred, ground_truth):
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

if __name__ == "__main__":
    domain = "crisis"
    ground_truth_jsonl = f"/home/mw/Downloads/eval_dir/{domain}.jsonl"
    model_output_jsonl = f"/home/mw/Downloads/eval_dir/latest-10-{domain}.jsonl"
    # model_output_jsonl = f"/home/mw/Downloads/eval_dir/latest-10-{domain}-12.jsonl"

    ground_truth_timelines = get_answer_timelines(ground_truth_jsonl)
    evaluator = rouge.TimelineRougeEvaluator(measures=["rouge_1"], rouge_computation="reimpl")

    # Store scores for metrics
    align_scores = defaultdict(float)
    date_scores = defaultdict(float)
    counters = defaultdict(int)
    counters_invalid = defaultdict(int)
    counter_invalid_reasons = defaultdict(int)
    counter = 0

    # Store all individual sample scores for statistics
    all_align_scores = []
    all_date_scores = []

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

            # Calculate all metrics using evaluate_all
            all_results = evaluator.evaluate_all(tl, ground_truth_timelines[domain])
            date_result = evaluate_dates(tl, ground_truth_timelines[domain])

            # do not count results with <3 retrievals (queries) in gen_text_store
            # if item["gen_text_store"].count("begin_of_query") < 3:
            #     counter_invalid_reasons["not_enough_retrievals"] += 1
            #     counters_invalid[domain] += 1
            #     continue

            # Store individual scores for domain averages
            # align_date_content_costs_many_to_one,align_date_costs
            align_score = all_results['align_date_content_costs_many_to_one']['rouge_1']['f_score']
            date_score = date_result["f_score"]

            align_scores[domain] += align_score
            date_scores[domain] += date_score
            counters[domain] += 1

            # Store individual scores for all-sample statistics
            all_align_scores.append(align_score)
            if counter > 25:
                pass
            all_date_scores.append(date_score)

    # Calculate individual averages for each metric
    align_averages = {}
    date_averages = {}

    for domain in align_scores:
        align_averages[domain] = align_scores[domain] / counters[domain]
        date_averages[domain] = date_scores[domain] / counters[domain]

    # Print all results
    print("ROUGE-1 F-scores (align_date_costs) per domain:")
    pprint(align_averages)
    print("\nDate F-scores per domain:")
    pprint(date_averages)

    print("\nCounters (valid timelines):")
    pprint(counters)
    print("Counters (invalid timelines):")
    pprint(counters_invalid)
    print("Counters (invalid reasons):")
    pprint(counter_invalid_reasons)

    # Calculate total averages
    total_invalid = sum(counters_invalid.values())
    total_valid = sum(counters.values())
    print(f"\nTotal valid timelines: {total_valid}, Total invalid timelines: {total_invalid}")

    total_align_average = sum(align_averages.values()) / len(align_averages) if align_averages else 0.0
    total_date_average = sum(date_averages.values()) / len(date_averages) if date_averages else 0.0

    print(f"Total ROUGE-1 (align) average: {total_align_average:.4f}")
    print(f"Total Date F-score average: {total_date_average:.4f}")

    # Statistics for all individual samples
    print("\n=== All Samples Statistics ===")
    if all_align_scores:
        print(f"ROUGE-1 (Align) All Samples - Mean: {np.mean(all_align_scores):.4f}, Std: {np.std(all_align_scores):.4f}, Min: {np.min(all_align_scores):.4f}, Max: {np.max(all_align_scores):.4f}")
    if all_date_scores:
        print(f"Date F-scores All Samples - Mean: {np.mean(all_date_scores):.4f}, Std: {np.std(all_date_scores):.4f}, Min: {np.min(all_date_scores):.4f}, Max: {np.max(all_date_scores):.4f}")

    # max date f1-score (from all samples, domains, not averaged)
    max_date_f1 = max(all_date_scores) if all_date_scores else 0.0
    print(f"Max Date F-score across all samples: {max_date_f1:.4f}")
    max_align_f1 = max(all_align_scores) if all_align_scores else 0.0
    print(f"Max ROUGE-1 (align) F-score across all samples: {max_align_f1:.4f}")

    # Create histograms for score distributions
    if align_averages or date_averages:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle('Distribution of Scores by Metric', fontsize=16)

        # Align scores histogram
        if align_averages:
            axes[0].hist(list(align_averages.values()), bins=20, alpha=0.7, color='blue', edgecolor='black')
            axes[0].set_title('ROUGE-1 F-scores (Align)')
            axes[0].set_xlabel('Score')
            axes[0].set_ylabel('Frequency')
            axes[0].grid(True, alpha=0.3)

        # Date scores histogram
        if date_averages:
            axes[1].hist(list(date_averages.values()), bins=20, alpha=0.7, color='red', edgecolor='black')
            axes[1].set_title('Date F-scores')
            axes[1].set_xlabel('Score')
            axes[1].set_ylabel('Frequency')
            axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('score_distributions.png', dpi=300, bbox_inches='tight')
        plt.show()

        # Print basic statistics for each metric
        print("\n=== Score Distribution Statistics ===")

        if align_averages:
            align_vals = list(align_averages.values())
            print(f"ROUGE-1 (Align) Domain Averages - Mean: {np.mean(align_vals):.4f}, Std: {np.std(align_vals):.4f}, Min: {np.min(align_vals):.4f}, Max: {np.max(align_vals):.4f}")

        if date_averages:
            date_vals = list(date_averages.values())
            print(f"Date F-scores Domain Averages - Mean: {np.mean(date_vals):.4f}, Std: {np.std(date_vals):.4f}, Min: {np.min(date_vals):.4f}, Max: {np.max(date_vals):.4f}")

# t17 0.0196 (0.069)
# crisis 0.0092 (0.025)
# entities

import json
import math
from collections import defaultdict
from datetime import datetime
from pprint import pprint
import matplotlib.pyplot as plt
import numpy as np
import re
from difflib import SequenceMatcher
from sklearn.metrics import pairwise_distances
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.stats import pearsonr, spearmanr
from ast import literal_eval as safe_eval

from llm_output_parser import parse_jsons, parse_json
from tilse.data.timelines import GroundTruth as TilseGroundTruth
from tilse.data.timelines import Timeline as TilseTimeline
from tilse.evaluation import rouge


# ---------- Parsing & normalization helpers ----------

def get_answer_timelines(eval_dataset):
    """Read ground-truth jsonl and build a mapping: question -> TilseGroundTruth(list of TilseTimeline)."""
    with open(eval_dataset, 'r', encoding='utf-8') as f:
        domain_timelines = defaultdict(list)
        for line in f:
            entry = safe_eval(line.strip('\n'))
            domain = entry["question"]
            tl = entry["answer"]
            if not tl:
                continue
            gt = {}
            for ts, event in safe_eval(tl):  # training data must be valid Python/JSON-like
                ts = ts.replace(' ', '')
                if "T" not in ts:  # entities (full date+time collapsed)
                    ts = datetime.strptime(ts, '%Y-%m-%d%H:%M:%S').date()
                elif ts.count('-') == 2:
                    ts = datetime.strptime(ts, '%Y-%m-%dT00:00:00').date()
                elif ts.count('-') == 1:
                    ts = datetime.strptime(ts, '%Y-%mT00:00:00').date()
                else:
                    ts = datetime.strptime(ts, '%YT00:00:00').date()
                gt[ts] = event
            domain_timelines[domain].append(TilseTimeline(gt))

    return {domain: TilseGroundTruth(timelines) for domain, timelines in domain_timelines.items()}


def post_process_llm(output):
    """Processes the direct LLM output -> list[dict] via tolerant parsing."""
    try:
        try:
            result = parse_json(output)
            assert isinstance(result, list)
        except Exception:
            result = parse_jsons(output)
            assert isinstance(result, list)
        return result
    except Exception as e:
        print("Postprocessing failed", e)
        print("Original content", output)
        return ""


def post_process_json(json_output):
    """Processes the json output from LLM to a timeline dictionary: {date: [events...]}"""
    pred_timeline = {}
    for tl in json_output or []:
        try:
            ts, event = tl['start'], tl['summary']
            if ts.count('-') == 2:
                ts = datetime.strptime(ts, '%Y-%m-%d').date()
            elif ts.count('-') == 1:
                ts = datetime.strptime(ts, '%Y-%m').date()
            else:
                ts = datetime.strptime(ts, '%Y').date()
            pred_timeline.setdefault(ts, []).append(event)
        except Exception:
            # wrong timestamp format -> discard it
            continue
    return pred_timeline


def evaluate_dates(pred: TilseTimeline, ground_truth: TilseGroundTruth):
    pred_dates = pred.get_dates()
    ref_dates = ground_truth.get_dates()
    shared = pred_dates.intersection(ref_dates)
    n_shared = len(shared)
    n_pred = len(pred_dates) or 1e-12  # avoid div-by-zero
    n_ref = len(ref_dates) or 1e-12
    prec = n_shared / n_pred
    rec = n_shared / n_ref
    f_score = 0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)
    return {'precision': prec, 'recall': rec, 'f_score': f_score}


# ---------- Retrieval analysis helpers ----------

def extract_queries(text):
    return re.findall(r"<\|begin_of_query\|>(.*?)<\|end_of_query\|>", text or "", re.DOTALL)


def average_similarity_seq(queries):
    if len(queries) <= 1:
        return 1.0
    total_sim, count = 0.0, 0
    for i in range(len(queries)):
        for j in range(i + 1, len(queries)):
            total_sim += SequenceMatcher(None, queries[i], queries[j]).ratio()
            count += 1
    return total_sim / count if count else 1.0


def average_similarity_tfidf(queries):
    if len(queries) <= 1:
        return 1.0
    tfidf = TfidfVectorizer().fit_transform(queries)
    dists = pairwise_distances(tfidf, metric="cosine")
    upper_tri = dists[np.triu_indices(len(queries), k=1)]
    return 1.0 - upper_tri.mean() if len(upper_tri) > 0 else 1.0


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


# ---------- Main ----------

if __name__ == "__main__":
    domain_name = "entities"
    ground_truth_jsonl = f"/home/mw/Downloads/eval_dir/{domain_name}.jsonl"
    # model_output_jsonl = f"/home/mw/Downloads/eval_dir/new_train/{domain_name}2.jsonl"
    # model_output_jsonl = f"/home/mw/Downloads/eval_dir/instruct/{domain_name}.jsonl"
    # model_output_jsonl = f"/home/mw/Downloads/eval_dir/s1/{domain_name}.jsonl"
    model_output_jsonl = f"/home/mw/Downloads/eval_dir/instruct/{domain_name}.jsonl"
    # model_output_jsonl = f"/home/mw/Downloads/eval_dir/latest-10-{domain_name}.jsonl"
    # model_output_jsonl = f"/home/mw/Downloads/eval_dir/latest-10-{domain_name}-12.jsonl"

    ground_truth_timelines = get_answer_timelines(ground_truth_jsonl)
    evaluator = rouge.TimelineRougeEvaluator(measures=["rouge_1"], rouge_computation="reimpl")

    # Aggregation stores
    align_sums = defaultdict(float)
    date_sums = defaultdict(float)
    valid_counts = defaultdict(int)
    invalid_counts = defaultdict(int)
    invalid_reasons = defaultdict(int)

    # Per-sample stats
    all_align_scores = []
    all_date_scores = []

    # Retrieval analysis stores (aligned with valid samples)
    query_counts = []
    query_div_seq = []
    query_div_tfidf = []
    query_div_jacc = []
    corresponding_align_scores = []

    # -------- Single pass over predictions --------
    with open(model_output_jsonl, "r", encoding='utf-8') as f:
        print("Processing entry...")
        counter = 0
        for line in f:
            item = json.loads(line.strip('\n'))
            pred_answer = item.get("pred_ans", "")
            question = item.get("question", "")
            stop_reason = item.get("stop_reason_final", "")

            # Build predicted timeline
            tl_json = post_process_llm(pred_answer)
            tl_dict = post_process_json(tl_json)

            # Validity check
            if not tl_dict or stop_reason != "finished":
                invalid_reasons[stop_reason] += 1
                invalid_counts[question] += 1
                continue

            pred_tl = TilseTimeline(tl_dict)

            # Metrics
            all_results = evaluator.evaluate_all(pred_tl, ground_truth_timelines[question])
            date_result = evaluate_dates(pred_tl, ground_truth_timelines[question])

            align_score = all_results['align_date_content_costs_many_to_one']['rouge_1']['f_score']
            date_score = date_result["f_score"]

            align_sums[question] += align_score
            date_sums[question] += date_score
            valid_counts[question] += 1

            all_align_scores.append(align_score)
            all_date_scores.append(date_score)

            # Retrieval metrics
            queries = extract_queries(item.get("gen_text_store", ""))
            query_counts.append(len(queries))
            query_div_seq.append(1 - average_similarity_seq(queries))
            query_div_tfidf.append(1 - average_similarity_tfidf(queries))
            query_div_jacc.append(1 - average_similarity_jaccard(queries))
            corresponding_align_scores.append(align_score)
            counter += 1

    # -------- Post-aggregation summaries --------
    align_averages = {d: (align_sums[d] / valid_counts[d]) for d in align_sums}
    date_averages = {d: (date_sums[d] / valid_counts[d]) for d in date_sums}

    print("ROUGE-1 F-scores (align_date_costs) per domain:")
    pprint(align_averages)
    print("\nDate F-scores per domain:")
    pprint(date_averages)

    print("\nCounters (valid timelines):")
    pprint(valid_counts)
    print("Counters (invalid timelines):")
    pprint(invalid_counts)
    print("Counters (invalid reasons):")
    pprint(invalid_reasons)

    total_invalid = sum(invalid_counts.values())
    total_valid = sum(valid_counts.values())
    print(f"\nTotal valid timelines: {total_valid}, Total invalid timelines: {total_invalid}")

    total_align_average = (sum(align_averages.values()) / len(align_averages)) if align_averages else 0.0
    total_date_average = (sum(date_averages.values()) / len(date_averages)) if date_averages else 0.0
    print(f"Total ROUGE-1 (align) average: {total_align_average:.4f}")
    print(f"Total Date F-score average: {total_date_average:.4f}")

    # Statistics for all individual samples
    print("\n=== All Samples Statistics ===")
    if all_align_scores:
        print(f"ROUGE-1 (Align) All Samples - Mean: {np.mean(all_align_scores):.4f}, "
              f"Std: {np.std(all_align_scores):.4f}, Min: {np.min(all_align_scores):.4f}, "
              f"Max: {np.max(all_align_scores):.4f}")
    if all_date_scores:
        print(f"Date F-scores All Samples - Mean: {np.mean(all_date_scores):.4f}, "
              f"Std: {np.std(all_date_scores):.4f}, Min: {np.min(all_date_scores):.4f}, "
              f"Max: {np.max(all_date_scores):.4f}")

    max_date_f1 = max(all_date_scores) if all_date_scores else 0.0
    print(f"Max Date F-score across all samples: {max_date_f1:.4f}")
    max_align_f1 = max(all_align_scores) if all_align_scores else 0.0
    print(f"Max ROUGE-1 (align) F-score across all samples: {max_align_f1:.4f}")

    # -------- Plots --------
    if align_averages or date_averages:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle('Distribution of Scores by Metric', fontsize=16)

        if align_averages:
            axes[0].hist(list(align_averages.values()), bins=20, alpha=0.7, color='blue', edgecolor='black')
            axes[0].set_title('ROUGE-1 F-scores (Align)')
            axes[0].set_xlabel('Score')
            axes[0].set_ylabel('Frequency')
            axes[0].grid(True, alpha=0.3)

        if date_averages:
            axes[1].hist(list(date_averages.values()), bins=20, alpha=0.7, color='red', edgecolor='black')
            axes[1].set_title('Date F-scores')
            axes[1].set_xlabel('Score')
            axes[1].set_ylabel('Frequency')
            axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('score_distributions.png', dpi=300, bbox_inches='tight')
        plt.show()

        print("\n=== Score Distribution Statistics ===")
        if align_averages:
            vals = list(align_averages.values())
            print(f"ROUGE-1 (Align) Domain Averages - Mean: {np.mean(vals):.4f}, "
                  f"Std: {np.std(vals):.4f}, Min: {np.min(vals):.4f}, Max: {np.max(vals):.4f}")
        if date_averages:
            vals = list(date_averages.values())
            print(f"Date F-scores Domain Averages - Mean: {np.mean(vals):.4f}, "
                  f"Std: {np.std(vals):.4f}, Min: {np.min(vals):.4f}, Max: {np.max(vals):.4f}")

    # -------- Retrieval vs Align plots & correlations --------
    if corresponding_align_scores:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Align Score vs Retrieval Metrics', fontsize=16)

        axes[0, 0].scatter(query_counts, corresponding_align_scores, alpha=0.6, edgecolors='black')
        axes[0, 0].set_title("#Queries vs Align Score")
        axes[0, 0].set_xlabel("# Queries")
        axes[0, 0].set_ylabel("Align ROUGE-1")
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].scatter(query_div_seq, corresponding_align_scores, alpha=0.6, edgecolors='black')
        axes[0, 1].set_title("SeqSim vs Align Score")
        axes[0, 1].set_xlabel("Sequence Diversity")
        axes[0, 1].set_ylabel("Align ROUGE-1")
        axes[0, 1].grid(True, alpha=0.3)

        axes[1, 0].scatter(query_div_tfidf, corresponding_align_scores, alpha=0.6, edgecolors='black')
        axes[1, 0].set_title("TF-IDF Cosine Diversity vs Align Score")
        axes[1, 0].set_xlabel("TF-IDF Cosine Diversity")
        axes[1, 0].set_ylabel("Align ROUGE-1")
        axes[1, 0].grid(True, alpha=0.3)

        axes[1, 1].scatter(query_div_jacc, corresponding_align_scores, alpha=0.6, edgecolors='black')
        axes[1, 1].set_title("Jaccard Diversity vs Align Score")
        axes[1, 1].set_xlabel("Jaccard Diversity")
        axes[1, 1].set_ylabel("Align ROUGE-1")
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig("align_score_vs_query_similarities.png", dpi=300, bbox_inches="tight")
        plt.show()

        # Correlations (guard for at least 2 samples)
        def safe_spearman(x, y):
            return spearmanr(x, y) if len(x) >= 2 and len(y) >= 2 else (float('nan'), float('nan'))

        corrs = {
            "# Queries": safe_spearman(query_counts, corresponding_align_scores),
            "Sequence Diversity": safe_spearman(query_div_seq, corresponding_align_scores),
            "TF-IDF Diversity": safe_spearman(query_div_tfidf, corresponding_align_scores),
            "Jaccard Diversity": safe_spearman(query_div_jacc, corresponding_align_scores),
        }

        for k, (r, p) in corrs.items():
            if math.isnan(r):
                print(f"{k} vs Align Score - insufficient data for Spearman r")
            else:
                    print(f"{k} vs Align Score - Spearman r: {r:.4f}, p-value: {p:.4g}")

        # -------- Combined diversity * query count analysis --------
        div_times_count_seq = np.array(query_div_seq) * np.array(query_counts)
        div_times_count_tfidf = np.array(query_div_tfidf) * np.array(query_counts)
        div_times_count_jacc = np.array(query_div_jacc) * np.array(query_counts)

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle('Align Score vs Diversity * Query Count', fontsize=16)

        axes[0].scatter(div_times_count_seq, corresponding_align_scores, alpha=0.6, edgecolors='black')
        axes[0].set_title("Sequence Diversity × #Queries")
        axes[0].set_xlabel("SeqDiv × #Queries")
        axes[0].set_ylabel("Align ROUGE-1")
        axes[0].grid(True, alpha=0.3)

        axes[1].scatter(div_times_count_tfidf, corresponding_align_scores, alpha=0.6, edgecolors='black')
        axes[1].set_title("TF-IDF Diversity × #Queries")
        axes[1].set_xlabel("TF-IDF × #Queries")
        axes[1].set_ylabel("Align ROUGE-1")
        axes[1].grid(True, alpha=0.3)

        axes[2].scatter(div_times_count_jacc, corresponding_align_scores, alpha=0.6, edgecolors='black')
        axes[2].set_title("Jaccard Diversity × #Queries")
        axes[2].set_xlabel("Jaccard × #Queries")
        axes[2].set_ylabel("Align ROUGE-1")
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig("align_score_vs_diversity_times_query_count.png", dpi=300, bbox_inches="tight")
        plt.show()

        # Correlation analysis
        corrs_combined = {
            "SeqDiv × #Queries": safe_spearman(div_times_count_seq, corresponding_align_scores),
            "TFIDF × #Queries": safe_spearman(div_times_count_tfidf, corresponding_align_scores),
            "Jaccard × #Queries": safe_spearman(div_times_count_jacc, corresponding_align_scores),
        }

        print("\n=== Correlation: Diversity × #Queries vs Align Score ===")
        for k, (r, p) in corrs_combined.items():
            if math.isnan(r):
                print(f"{k} - insufficient data for Spearman r")
            else:
                print(f"{k} - Spearman r: {r:.4f}, p-value: {p:.4g}")

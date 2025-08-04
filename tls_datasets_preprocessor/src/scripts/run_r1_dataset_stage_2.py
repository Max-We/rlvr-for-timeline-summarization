import argparse
import os
import json
from pprint import pprint

from spacy.matcher.dependencymatcher import defaultdict

parser = argparse.ArgumentParser()
parser.add_argument('--dataset_dir', type=str, required=True, help='Path to the dataset directory')
parser.add_argument('--output_dir', type=str, default='.', help='Path to the output directory')

if __name__ == "__main__":
    args = parser.parse_args()

    dataset_dir = args.dataset_dir
    output_dir = args.output_dir

    if not os.path.exists(dataset_dir):
        raise FileNotFoundError(f"Dataset directory '{dataset_dir}' does not exist.")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    tls_dataset_name = os.path.basename(os.path.normpath(dataset_dir))
    print(f"Processing dataset: {tls_dataset_name}")
    output_path = os.path.join(output_dir, f"{tls_dataset_name}_stage_2_dataset.jsonl")
    print(f"Writing output to {output_path}")
    domain_counter = defaultdict(int)

    # First pass: collect all timelines per domain
    domain_data = {}
    domain_names = [name for name in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, name))]
    assert len(domain_names) > 0, f"No domains found in {dataset_dir}. Please check the directory structure."

    for domain_name in domain_names:
        domain_dir = os.path.join(dataset_dir, domain_name)
        timeline_path = os.path.join(domain_dir, "timelines.jsonl")
        keywords_path = os.path.join(domain_dir, "keywords.json")

        # load keywords
        with open(keywords_path, 'r', encoding='utf-8') as keywords_file:
            keywords = json.load(keywords_file)
            keywords = max(keywords, key=len)

        # load timelines
        timelines = []
        with open(timeline_path, 'r', encoding='utf-8') as timeline_file:
            for timeline in timeline_file:
                timeline = eval(timeline.strip())
                if len(timeline) > 0:
                    timelines.append(timeline)

        domain_data[domain_name] = {
            'keywords': keywords,
            'timelines': timelines
        }

    with open(output_path, 'w', encoding='utf-8') as f:
        idx = 0
        for domain_name in domain_names:
            print(f"Processing domain: {domain_name}...")
            data = domain_data[domain_name]
            timelines = data['timelines']
            keywords = data['keywords']

            original_count = len(timelines)
            if original_count == 0:
                continue

            # Calculate how many complete cycles needed to get at least 5 timelines
            cycles_needed = (5 + original_count - 1) // original_count  # Ceiling division

            # Generate complete cycles to ensure equal frequency
            for cycle in range(cycles_needed):
                for timeline in timelines:
                    domain_counter[domain_name] += 1
                    record = {
                        "idx": idx,
                        "question": keywords,
                        "answer": str(timeline),
                        "gen_text_store": "",
                        "domain": domain_name,
                        "tl_len": len(timeline),
                    }
                    f.write(json.dumps(record) + "\n")
                    idx += 1

    print(f"Finished processing {len(domain_names)} domains. Total records: {idx}.")
    pprint(domain_counter)
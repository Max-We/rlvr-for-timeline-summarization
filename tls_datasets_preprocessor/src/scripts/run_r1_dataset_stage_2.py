import argparse
import os
import json
from pprint import pprint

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
    with open(output_path, 'w', encoding='utf-8') as f:
        domain_names = [name for name in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, name))]
        assert len(domain_names) > 0, f"No domains found in {dataset_dir}. Please check the directory structure."

        idx = 0
        num_repeats = 5
        for _ in range(num_repeats):
            for domain_name in domain_names:
                print(f"Processing domain: {domain_name}...")
                domain_dir = os.path.join(dataset_dir, domain_name)
                timeline_path = os.path.join(domain_dir, "timelines.jsonl")
                keywords_path = os.path.join(domain_dir, "keywords.json")

                # load keywords
                with open(keywords_path, 'r', encoding='utf-8') as keywords_file:
                    keywords = json.load(keywords_file)
                    keywords = max(keywords, key=len)  # get the longest keyword string, all others are just abbreviations

                # load timelines
                with open(timeline_path, 'r', encoding='utf-8') as timeline_file:
                    for timeline in timeline_file:
                        timeline = eval(timeline.strip())
                        record = {
                            "idx": idx,
                            "question": keywords,
                            "answer": str(timeline),
                            "gen_text_store": "",  # required by r1-searcher codebase
                            "domain": domain_name,
                            "tl_len": len(timeline),
                        }
                        f.write(json.dumps(record) + "\n")
                        idx += 1

    print(f"Finished processing {len(domain_names)} domains. Total records: {idx}.")
import json
import random
import argparse
import os

from tls_datasets_preprocessor.src.scripts.run_wiki_fetch import FAMOUS_PEOPLE


def generate_jsonl_record(record_id, name):
    """
    Generates a complete JSON record with random data according to the specified structure.
    """
    # Determine a random timeline length for this record (between 15 and 30)
    timeline_length = random.randint(15, 30)

    # Assemble the final dictionary for the JSON record
    record = {
        "idx": record_id,
        "question": name.lower(),
        "answer": "",  # This field is not used in this context
        "gen_text_store": "",
        "domain": "wikipedia",
        "tl_len": timeline_length
    }
    return record


if __name__ == "__main__":
    # --- Argument Parsing ---
    parser = argparse.ArgumentParser(description="Generate a JSONL dataset with fake timeline metadata.")
    parser.add_argument('--num_records', type=int, required=True, help='Number of records to generate.')
    parser.add_argument('--output_dir', type=str, default='.', help='Path to the output directory.')
    args = parser.parse_args()

    # --- Directory and Path Setup ---
    output_dir = args.output_dir
    num_records = args.num_records

    # --- Handle number of records vs. available names ---
    if num_records > len(FAMOUS_PEOPLE):
        print(f"Warning: Requested {num_records} records, but only {len(FAMOUS_PEOPLE)} unique names are available.")
        print(f"Generating {len(FAMOUS_PEOPLE)} records instead.")
        num_records = len(FAMOUS_PEOPLE)

    if not os.path.exists(output_dir):
        print(f"Output directory '{output_dir}' does not exist. Creating it...")
        os.makedirs(output_dir, exist_ok=True)

    # --- File Generation ---
    dataset_name = "wiki_stage_1"
    output_path = os.path.join(output_dir, f"{dataset_name}_dataset.jsonl")

    print(f"Processing dataset: {dataset_name}")
    print(f"Writing output to {output_path}")

    # Select a unique sample of names from the list
    selected_names = random.sample(FAMOUS_PEOPLE, num_records)

    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            # Loop through the unique names to create records
            for idx, name in enumerate(selected_names):
                # Generate a single record, passing the current index and unique name
                record = generate_jsonl_record(idx, name)
                # Convert the dictionary to a JSON string and write it to the file
                f.write(json.dumps(record) + "\n")

        print(f"Finished processing. Total records generated: {num_records}.")

    except IOError as e:
        print(f"Error writing to file: {e}")

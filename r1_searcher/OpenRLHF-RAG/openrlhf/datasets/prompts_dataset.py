from torch.utils.data import Dataset
from tqdm import tqdm


def preprocess_data(data, input_template=None, input_key="input", apply_chat_template=None) -> str:
    n = 3
    question = data["question"]
    idx = data["idx"]
    assert "domain" in data, "Domain information is missing in the data."
    assert "tl_len" in data, "Timeline length information is missing in the data."
    domain = data["domain"]
    tl_len = data["tl_len"]

    if apply_chat_template:
        messages_chat=[
            {"role": "system","content": f"""You are a helpful assistant.
Given a topic, you should generate a timeline about it by first thinking about the reasoning process in the mind and then providing the final answer.
Directly output your answer in the following format, as a list with k={tl_len} items: [{{"start": <date|format as "2023-02-02", cannot be empty, must include specific year, month, and day>, "summary": "<event description|no quotes allowed>"}}, ...] ## example with k=1 entry: [{{"start": "2023-02-02", "summary": "An event happens."}}]]
The output format of reasoning process and final timeline answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., "<think> reasoning process here </think>\n\n<answer> final timeline answer here </answer>". The thinking process **should not** contain a timeline answer, **only the final answer** should contain the timeline answer.
During the thinking process, at least n={n} times, **you should perform searching for background knowledge** with the format of "<|begin_of_query|> search query (only list keywords, such as **"keyword_1 keyword_2 ..."**)<|end_of_query|>". **A query must involve only a single triple**.
Then, the search system will provide you with the retrieval information with the format of "<|begin_of_documents|> ...search results... <|end_of_documents|>"."""},
            {"role": "user", "content":question}
        ]
        prompt = apply_chat_template(messages_chat, tokenize=False, add_generation_prompt=True) + "<think>"
    else:
        # stage-1 prompt
#         base_prompt = f"""The User provides a topic, and the assistant generates a timeline for it.
# Given a topic, the assistant should generate a timeline about it by first thinking about the reasoning process in the mind and then providing the final answer.
# The assistant outputs the answer directly in the following format, as a list with k={tl_len} items: [{{"start": <date|format as "2023-02-02", cannot be empty, must include specific year, month, and day>, "summary": "<event description|no quotes allowed>"}}, ...] ## example with k=1 entry: [{{"start": "2023-02-02", "summary": "An event happens."}}]]
# The output format of reasoning process and final timeline answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., "<think> reasoning process here </think>\n\n<answer> final answer here </answer>".
# During the thinking process, at least n={n} times, **the Assistant should perform searching for background knowledge** with the format of "<|begin_of_query|> search query (only list keywords, such as **"keyword_1 keyword_2 ..."**)<|end_of_query|>". **A query must involve only a single triple**. The thinking process **should not** contain a timeline answer, **only the final answer** should contain the timeline answer.
# Then, the search system will provide the Assistant with the retrieval information with the format of "<|begin_of_documents|> ...search results... <|end_of_documents|>".
#
# User:{question}
# Assistant: <think>"""
        # stage-2 prompt
        base_prompt = f"""The User provides a topic, and the assistant generates a timeline for it.
Given a topic, the assistant should generate a timeline about it by first thinking about the reasoning process and then providing the final answer.
The assistant has access to a news database containing news articles with content and publication dates. The assistant should use this news database extensively to search for relevant information about the topic, focusing on events that occurred up to 2018.
The assistant outputs the answer directly in the following format, as a list with k={tl_len} items: [{{"start": <date|format as "YYYY-MM-DD", cannot be empty, must include specific year, month, and day>, "summary": "<event description|no quotes allowed>"}}, ...] ## example with k=1 entry: [{{"start": "2013-02-02", "summary": "An event happens."}}]
The output format of reasoning process and final timeline answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., "<think> reasoning process here </think>\n\n<answer> final answer here </answer>".
During the thinking process, at least n={n} times, **the Assistant should perform searching for background knowledge** with the format of "<|begin_of_query|> search query (only list keywords, such as **"keyword_1 keyword_2 ..."**)<|end_of_query|>". **A query must involve only a single triple**.
The thinking process **should not** contain a timeline answer, **only the final answer** should contain the timeline answer.
Then, the search system will provide the Assistant with the retrieval information with the format of "<|begin_of_documents|> ...search results... <|end_of_documents|>".

User:{question}
Assistant: <think>"""
        prompt = base_prompt

    return domain + "<|domain_idx_split|>" + str(idx) + "<|idx_prompt_split|>" + prompt


class PromptDataset(Dataset):
    """
    Dataset for PPO model

    Args:
        dataset: dataset for PPO model
        tokenizer: tokenizer for PPO model
        max_length: max length of input
    """

    def __init__(
        self,
        dataset,
        tokenizer,
        strategy,
        input_template=None,
    ) -> None:
        super().__init__()
        self.strategy = strategy
        self.tokenizer = tokenizer

        # chat_template
        self.input_template = input_template
        input_key = getattr(self.strategy.args, "input_key", None)
        apply_chat_template = getattr(self.strategy.args, "apply_chat_template", False)

        if apply_chat_template:
            apply_chat_template = self.tokenizer.apply_chat_template

        self.prompts = []
        for data in tqdm(dataset, desc="Preprocessing data", disable=not self.strategy.is_rank_0()):
            prompt = preprocess_data(data, input_template, input_key, apply_chat_template)
            self.prompts.append(prompt)
        # print("len(self.prompts):",len(self.prompts))
        # print("self.prompts[0:5]:",self.prompts[0:5])
        # kill

    def __len__(self):
        length = len(self.prompts)
        return length

    def __getitem__(self, idx):
        return self.prompts[idx]

import dashscope
from http import HTTPStatus
from openai import OpenAI
import json

DASHSCOPE_API_KEY = "YOUR_API_KEY"
OPENAI_API_KEY = "YOUR_API_KEY"
client = OpenAI(api_key=OPENAI_API_KEY)
local_client = OpenAI(
    api_key="NOT_USED",
    base_url="http://localhost:8000/v1"
)


def query_model(model: str, raw_prompt: str):
    return query_qwen_local(model, raw_prompt)

    # if 'qwen' in model:
    #     return query_qwen(model, raw_prompt)
    # elif 'gpt' in model:
    #     return query_gpt(model, raw_prompt)
    # return "Error: Model not supported."


def query_qwen(model: str, raw_prompt: str):
    response = dashscope.Generation.call(
        api_key=DASHSCOPE_API_KEY,
        model=model,
        prompt=raw_prompt,
        result_format='message',
        use_raw_prompt=True
    )
    if response.status_code == HTTPStatus.OK:
        return response.output.choices[0].message.content
    else:
        err = 'Error code: %s, error message: %s' % (
            response.code,
            response.message,
        )
        return err


def query_gpt(model: str, raw_prompt: str):
    response = client.chat.completions.create(
        model=model, 
        messages={"role": "user", "content": raw_prompt}
    )
    return response.choices[0].message.content


# def query_qwen_local(model: str, raw_prompt: str):
#     try:
#         response = local_client.chat.completions.create(
#             model=model,
#             messages=[{"role": "user", "content": raw_prompt}]
#         )
#         return response.choices[0].message.content
#     except Exception as e:
#         return f"Error connecting to local model: {e}"

def query_qwen_local(model: str, raw_prompt: str):
    try:
        response = local_client.completions.create(
            model=model,
            prompt=raw_prompt,
            max_tokens=8000,
            timeout=300*5,
        )

        assert response.choices[0].finish_reason != 'length', "Model output is too long, please reduce the input length or increase the max tokens limit."
        if response.choices[0].finish_reason == 'length':
            print(response)
        print(response)
        return response.choices[0].text
    except Exception as e:
        return f"Error connecting to local model: {e}"

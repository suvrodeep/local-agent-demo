import os
import dotenv
import requests
from pathlib import Path

LLM_ENDPOINT = "http://127.0.0.1:1234/v1/chat/completions"
# MODEL_NAME = "google/gemma-4-e4b"
MODEL_NAME = "google/gemma-4-12b-qat"
MAX_OUTPUT_TOKENS = 1024

dotenv.load_dotenv(Path(__file__).resolve().with_name("cred.env"), override=True)
api_key = os.getenv("LLM_API_KEY", None)

if not api_key:
    raise RuntimeError("Set the LLM_API_KEY environment variable before running.")


def main():
    headers = {"Authorization": f"Bearer {api_key}"}
    
    for enable_thinking in (False, True):
        messages = [
                # {
                #     "role": "system",
                #     "content": (
                #         "<|think|>\nYou are a helpful assistant." if enable_thinking else "You are a helpful assistant."
                #     ),
                # },
                {
                    "role": "user",
                    "content": (
                        "Solve this: A box has 3 bags with 4 apples each, "
                        "and 2 more apples are added. Give the answer and a brief explanation."
                    ),
                }
            ]
        
        payload = {
            "model": MODEL_NAME,
            "messages": messages,
            "max_tokens": MAX_OUTPUT_TOKENS,
            # "chat_template_kwargs": {"enable_thinking": enable_thinking},
            "reasoning_effort": "low" if enable_thinking else "none",
        }
    
        print(f"\n--- enable_thinking={enable_thinking} ---")
        response = requests.post(
            LLM_ENDPOINT,
            json=payload,
            headers=headers,
            timeout=120,
        )
        response.raise_for_status()
        print(response.json()["choices"][0]["message"]["content"])
        print(str(response.json()['usage']))

if __name__ == "__main__":
    main()

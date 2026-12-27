import os
import json
import argparse
import requests
import re
from pathlib import Path
from typing import Dict
from pypdf import PdfReader
from sympy.codegen.ast import none
from transformers import AutoTokenizer
from llama_cpp import Llama
from tempfile import NamedTemporaryFile
from typing import Dict, Optional
import dotenv

# --- Configuration ---
# You can update these values or move them to environment variables
LLM_ENDPOINT = "http://127.0.0.1:1234/v1/chat/completions"
dotenv.load_dotenv(Path(__file__).resolve().with_name("cred.env"), override=True)
LLM_API_KEY = os.getenv("LLM_API_KEY", None)  # Replace with your actual API key or set as an environment variable

if not LLM_API_KEY:
    raise RuntimeError("Set LLM_API_KEY environment variable.")

# MODEL_NAME = "google/gemma-4-12b-qat"
MODEL_NAME = "google/gemma-4-e4b"

from transformers import AutoTokenizer

GGUF_PATH = r"D:/lmstudio/models/lmstudio-community/gemma-4-E4B-it-GGUF/gemma-4-E4B-it-Q4_K_M.gguf"
CONTEXT_TOKEN_LIMIT = 11_000  # Set this to the context limit configured in LM Studio
MAX_OUTPUT_TOKENS = 1024  # Set this to the maximum output tokens you want from the LLM
SAFETY_MARGIN_TOKENS = 512

# Initialize the tokenizer
tokenizer = Llama(
    model_path=GGUF_PATH,
    vocab_only=True,
    verbose=False,
)

def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extracts all text from a single PDF file."""
    text = ""
    try:
        reader = PdfReader(pdf_path)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    except Exception as e:
        print(f"Warning: Could not read {pdf_path} - {e}")
    
    return text.strip()

# --- Summarization Function ---
def summarize_content_with_llm(content: str) -> str:
    if not content or len(content.strip()) < 10:
        return "Empty or too short to summarize."

    prompt_prefix = "Summarize this text concisely, preserving key facts:\n\n"
    prompt_tokens = len(
        tokenizer.tokenize(
            prompt_prefix.encode("utf-8"),
            add_bos=False,
            special=False,
        )
    )
    content_budget = (
        CONTEXT_TOKEN_LIMIT
        - MAX_OUTPUT_TOKENS
        - SAFETY_MARGIN_TOKENS
        - prompt_tokens
    )

    if content_budget <= 0:
        raise ValueError("The configured context limit leaves no room for input text.")

    # Helper functions for token counting and splitting
    def token_count(text: str) -> int:
        return len(
            tokenizer.tokenize(
                text.encode("utf-8"),
                add_bos=False,
                special=False,
            )
        )

    # Split text into chunks that fit within the token budget
    def split_to_fit(text: str) -> list[str]:
        paragraphs = [
            paragraph.strip()
            for paragraph in re.split(r"(?:\r?\n[ \t]*){2,}", text.strip())
            if paragraph.strip()
        ]

        chunks = []
        current = ""

        for paragraph in paragraphs:
            candidate = f"{current}\n\n{paragraph}" if current else paragraph

            if token_count(candidate) <= content_budget:
                current = candidate
                continue

            if current:
                chunks.append(current)
                current = ""

            paragraph_tokens = tokenizer.tokenize(
                paragraph.encode("utf-8"),
                add_bos=False,
                special=False,
            )

            if len(paragraph_tokens) > content_budget:
                for start in range(0, len(paragraph_tokens), content_budget):
                    piece_tokens = paragraph_tokens[start : start + content_budget]
                    chunks.append(
                        tokenizer.detokenize(piece_tokens).decode("utf-8", errors="replace")
                    )
            else:
                current = paragraph

        if current:
            chunks.append(current)

        return chunks

    # Summarize each chunk and iteratively summarize until one summary remains
    def summarize_once(text: str) -> str:
        payload = {
            "model": MODEL_NAME,
            "messages": [
                {"role": "user", "content": f"{prompt_prefix}{text}"}
            ],
            "max_tokens": MAX_OUTPUT_TOKENS,
            "reasoning_effort": "low",  # Adjust as needed
        }
        response = requests.post(
            LLM_ENDPOINT,
            json=payload,
            headers={"Authorization": f"Bearer {LLM_API_KEY}"},
            timeout=120,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()

    summaries = [summarize_once(chunk) for chunk in split_to_fit(content)]

    while len(summaries) > 1:
        summaries = [
            summarize_once(chunk)
            for chunk in split_to_fit("\n\n".join(summaries))
        ]

    if len(summaries) == 1:
        return summaries[0]
    else:
        return "Summary could not be generated."

# --- Atomic JSON Save Function ---
def save_json_atomic(path: Path, data: Dict[str, str]) -> None:
    temp_path: Optional[Path] = None

    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            json.dump(data, temp_file, indent=4, ensure_ascii=False)

        os.replace(temp_path, path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Extract text from PDFs and summarize using an LLM.")
    parser.add_argument("input_path", type=str, help="Absolute path to the directory to search.")
    parser.add_argument("output_dir", type=str, help="Directory where JSON files will be saved (e.g., ./app/data).")
    
    args = parser.parse_args()
    
    input_dir = Path(args.input_path)
    output_base_dir = Path(args.output_dir)
    
    # Ensure output directory exists
    output_base_dir.mkdir(parents=True, exist_ok=True)
    
    content_json_path = output_base_dir / "content.json"
    summaries_json_path = output_base_dir / "summaries.json"

    if not input_dir.is_dir():
        print(f"Error: The path {args.input_path} is not a valid directory.")
        return

    content_data: Dict[str, str] = {}
    summary_data: Dict[str, str] = {}

    save_json_atomic(content_json_path, content_data)
    save_json_atomic(summaries_json_path, summary_data)

    print(f"Searching for PDF files in: {input_dir}...")

    # Recursive search for .pdf files
    for pdf_file in input_dir.rglob("*"):
        if pdf_file.suffix.lower() == ".pdf":
            print(f"Processing: {pdf_file.name}")
            
            # 1. Extract
            content = extract_text_from_pdf(pdf_file)
            abs_path = str(pdf_file.absolute())
            content_data[abs_path] = content
            save_json_atomic(content_json_path, content_data)
            
            # 2. Summarize
            print(f"  -> Summarizing...")
            summary = summarize_content_with_llm(content)
            summary_data[abs_path] = summary
            save_json_atomic(summaries_json_path, summary_data)

    # # Save Content JSON
    # try:
    #     with open(content_json_path, 'w', encoding='utf-8') as f:
    #         json.dump(content_data, f, indent=4, ensure_ascii=False)
    #     print(f"\nSaved content to: {content_json_path}")
    # except Exception as e:
    #     print(f"Error saving content JSON: {e}")

    # # Save Summaries JSON
    # try:
    #     with open(summaries_json_path, 'w', encoding='utf-8') as f:
    #         json.dump(summary_data, f, indent=4, ensure_ascii=False)
    #     print(f"Saved summaries to: {summaries_json_path}")
    # except Exception as e:
    #     print(f"Error saving summaries JSON: {e}")

if __name__ == "__main__":
    main()

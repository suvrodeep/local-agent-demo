# Local LLM Agents

This project contains Python experiments for working with a local LLM server.
It provides utilities for:

- Extracting text from PDF documents.
- Splitting large documents into context-sized chunks.
- Summarizing PDF content with a local model served through an OpenAI-compatible API.
- Testing reasoning behavior with and without a low-reasoning setting.
- Saving extracted text and generated summaries as JSON files.

The scripts expect a model server at `http://127.0.0.1:1234/v1/chat/completions`,
such as LM Studio.

## Project layout

- `app/extract_pdfs.py` - recursively processes PDF files, extracts their text,
  summarizes them, and writes `content.json` and `summaries.json` to the requested
  output directory.
- `app/test_thinking.py` - sends a sample prompt to the local model with two
  reasoning-effort settings.
- `app/data/content.json` - generated extracted text, keyed by PDF path.
- `app/data/summaries.json` - generated summaries, keyed by PDF path.

## Setup

Install the required Python packages:

```bash
pip install python-dotenv requests pypdf llama-cpp-python transformers
```

Create `app/cred.env` with your local model server API key:

```env
LLM_API_KEY=your-api-key
```

Update `LLM_ENDPOINT`, `MODEL_NAME`, and `GGUF_PATH` in the scripts as needed
for your local server and model.

## Usage

Extract and summarize PDFs recursively:

```bash
python app/extract_pdfs.py "path/to/pdf-directory" "app/data"
```

Run the local reasoning test:

```bash
python app/test_thinking.py
```

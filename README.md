# ⚖️ LegalGPT

A voice-enabled AI legal assistant built with Streamlit. Upload a legal PDF, ask questions about it by text or voice, translate the answers, or compare two contracts.

## Features

- **Document Q&A:** retrieval-augmented answers based on the uploaded PDF
- **Voice questions:** record with your microphone or upload a WAV file, and it is transcribed to text
- **Spoken answers:** play the answer back as audio
- **Translation:** Hindi, Tamil, Telugu, Marathi, Bengali, French, German and Spanish
- **Contract comparison:** AI comparison of two PDFs

## How it works

```
PDF → text extraction → chunking → embeddings → FAISS index
                                                     │
question (typed or transcribed) → top 3 chunks ──────┘
                                        │
                                        ▼
                             LLM via OpenRouter → answer
```

## Tech stack

| Part | Tool |
|---|---|
| UI | Streamlit |
| PDF parsing | PyMuPDF |
| Chunking | LangChain `RecursiveCharacterTextSplitter` (500 characters, 50 overlap) |
| Embeddings | Sentence Transformers `all-MiniLM-L6-v2` |
| Vector search | FAISS (`IndexFlatL2`) |
| LLM | OpenRouter free models router (`openrouter/free`) |
| Speech to text | SpeechRecognition (Google Web Speech API) |
| Text to speech | gTTS |
| Translation | googletrans |

## Getting started

### Prerequisites

- Python 3.10
- An [OpenRouter](https://openrouter.ai) API key

### Installation

```bash
git clone https://github.com/DHINAr04/LegalGPT.git
cd LegalGPT
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Configuration

```bash
export OPENROUTER_API_KEY="your-key"          # Windows PowerShell: $env:OPENROUTER_API_KEY="your-key"
```

> **Note:** the app uses `openrouter/free`, which costs nothing and picks an available free model for each request, so answer quality can vary. Free models have daily request limits and providers may log prompts, so avoid confidential documents. To use a different model, change it in `fetch_answer()`.

### Run

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`. The repository also includes a Dev Container configuration for GitHub Codespaces.

### Deploy on Streamlit Community Cloud

1. Create an app from this repository with `app.py` as the main file, and choose Python 3.10 in the advanced settings.
2. Add your key under **Settings → Secrets**:

```toml
OPENROUTER_API_KEY = "your-key"
```

The first load can take a while, as the embedding model has to download.

## Usage

**Single Document tab**

1. Upload a legal PDF.
2. Type a question, record it with the microphone (allow browser access), or upload a WAV file. A recording or file takes priority over typed text, so clear it to type a new question.
3. Read the answer, then optionally play or translate it.

**Compare Documents tab**

1. Upload two PDFs.
2. The comparison is generated automatically.

## Project structure

```
LegalGPT/
├── .devcontainer/devcontainer.json
├── .streamlit/runtime.txt
├── app.py
└── requirements.txt
```

## Limitations

- Comparison uses only the first 3,000 characters of each document.
- Scanned (image-only) PDFs are not supported, as there is no OCR.
- Voice recognition is English only. Live recording needs `localhost` or HTTPS.
- Spoken playback reads the original answer in an English voice, not the translation.
- Translation and both voice features rely on free Google services, so they need internet access and can occasionally fail.
- Document text excerpts are sent to OpenRouter, so avoid uploading confidential files.

## Disclaimer

LegalGPT is for educational purposes and does not provide legal advice. Verify answers with a qualified lawyer.

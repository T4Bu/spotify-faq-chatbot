# SpotBot

An FAQ chatbot for Spotify built with LangChain, Claude API, and ChromaDB. Answers user questions by retrieving relevant FAQ entries and generating responses using retrieval-augmented generation (RAG).

## Setup

Requires Python 3.9+

```bash
cd spotify-faq-chatbot
python3 -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate            # Windows
pip install -r requirements.txt
```

Add your Anthropic API key to the `.env` file:

```
ANTHROPIC_API_KEY=sk-ant-your-key-here
```

## Usage

```bash
python spotify_faq_chatbot.py
```

Ask questions about Spotify accounts, subscriptions, playback, playlists, privacy, and troubleshooting. Type `quit` to exit.

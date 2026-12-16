# LangGraph RAG

A Streamlit chatbot that uses LangGraph tools to answer questions about an uploaded
PDF, search the web, and retrieve stock prices.

## Interface

![LangGraph PDF chatbot interface](assets/langgraph-rag-ui.png)

The sidebar shows the current chat, PDF uploader, indexed document summary, and
past conversations. In this capture, `merged.pdf` is reported as indexed into
6 chunks from 3 pages; the notice below the uploader indicates that the same file
was already processed for this chat. The main panel contains the conversation and
the input box for asking questions.

The captured conversation also shows an inconsistency: the assistant says it has
no PDF even though the sidebar reports one as indexed. Those replies are not a
successful document-grounded answer; they show that retrieval did not work in
this particular capture.

## Setup

1. Use Python 3.10 or newer and install the dependencies:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and add your API keys:

   ```text
   GROQ_API_KEY=your_groq_api_key
   ALPHAVANTAGE_API_KEY=your_alpha_vantage_api_key
   ```

3. Start the app:

   ```powershell
   streamlit run front_end.py
   ```

Upload a PDF in the sidebar to index it for the current chat. Uploaded documents,
the local SQLite chat database, and API credentials are excluded from Git.

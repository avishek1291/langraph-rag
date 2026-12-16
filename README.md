# LangGraph RAG

A Streamlit chatbot that uses LangGraph tools to answer questions about an uploaded
PDF, search the web, and retrieve stock prices.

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

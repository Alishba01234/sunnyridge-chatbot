# Sunnyridge Solutions — Autonomous AI Chatbot

Multi-user agentic RAG chatbot powered by Gemini, Pinecone, and OpenAI Agents SDK.

## Project Structure

sunnyridge-chatbot/
├── backend/
│   ├── app.py
│   ├── agent_pipeline.py
│   ├── tools.py
│   ├── auth.py
│   ├── database.py
│   ├── my_docs/
│   │   └── sunnyridge_content.txt
│   └── requirements.txt
└── frontend/
    └── src/
        ├── App.jsx
        └── App.css

## Backend Setup

1. Create and activate virtual environment:
   python -m venv venv
   venv\Scripts\activate        # Windows
   source venv/bin/activate     # Mac/Linux

2. Install dependencies:
   pip install -r requirements.txt

3. Create a .env file in the backend folder:
   PINECONE_API_KEY=your_key
   PINECONE_INDEX_NAME=sunnyridge-index
   GEMINI_API_KEY=your_key
   TAVILY_API_KEY=your_key
   GMAIL_USER=your_email@gmail.com
   GMAIL_APP_PASSWORD=your_16char_app_password
   SECRET_KEY=your_long_random_secret_string

4. Run the server:
   uvicorn app:app --reload

## Frontend Setup

1. cd frontend
2. npm install
3. npm run dev

## How to Clone

git clone https://github.com/YOUR_USERNAME/sunnyridge-chatbot.git
cd sunnyridge-chatbot

Then follow the Backend Setup and Frontend Setup steps above.
You will need to create your own .env file with your own API keys.
The .env file is intentionally not included in this repository.

## Notes
- The .env file is NOT included — create it manually with your own API keys
- sunnyridge.db is created automatically on first server start
- Python 3.11+ recommended

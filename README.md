# Medical Q&A Chatbot with RAG

A retrieval-augmented chatbot that answers medical questions from a medical reference book. A LangChain pipeline loads the PDF, splits it into chunks, embeds them into a Pinecone vector database, retrieves the passages relevant to a question, and has an OpenAI model answer from those passages only. A Flask backend serves the chat endpoint and a simple chat page.

> General information only, not a substitute for professional medical advice.

## Tech stack
Python · LangChain · Hugging Face embeddings (`all-MiniLM-L6-v2`) · Pinecone · OpenAI (`gpt-4o-mini`) · Flask

## How it works
1. **Load** – `PyPDFLoader` reads the book; each page becomes a `Document` (source and page number kept as metadata).
2. **Chunk** – `RecursiveCharacterTextSplitter` cuts pages into 500-character chunks with a 20-character overlap.
3. **Embed** – each chunk becomes a 384-dimension vector with `all-MiniLM-L6-v2`.
4. **Store** – vectors go into a Pinecone serverless index (`medical-chatbot`, 384 dimensions, cosine similarity).
5. **Retrieve and answer** – the question is embedded, the 3 most similar chunks are retrieved, and the LLM answers using only them. If the answer isn't in them, it says it doesn't know. The answer shows its source pages.

## Project structure
```
medical_chatbot.ipynb   # steps 1–5, run once to fill the Pinecone index and test answers
app.py                  # Flask app: connects to the index, /get chat endpoint
templates/chat.html     # chat page
requirements.txt
.env.example            # copy to .env and add your keys
```

## Setup
```bash
git clone https://github.com/Eshan-kumar-jain/Medical-chatbot-with-Rag.git
cd Medical-chatbot-with-Rag
python -m venv venv
venv\Scripts\activate          # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your keys (a free Pinecone Starter account is enough):
```
OPENAI_API_KEY=...
PINECONE_API_KEY=...
```

Put a medical PDF in the project folder. The book is not included in the repo because of its size and copyright.

## Run
1. Open `medical_chatbot.ipynb` and run all cells once. This builds the Pinecone index and prints some test answers.
2. Start the web app:
   ```bash
   python app.py
   ```
3. Open http://localhost:8080 and ask a question, for example "What is acne?"

## Acknowledgement
Based on the medical chatbot tutorial by DSwithBappy (entbappy).

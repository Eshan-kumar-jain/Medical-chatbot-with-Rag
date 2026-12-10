"""Flask web app for the medical RAG chatbot.

Run the notebook once first: it fills the Pinecone index with the book's chunks.
Then start the app with:  python app.py   and open http://localhost:8080
"""
import os

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_pinecone import PineconeVectorStore

load_dotenv()  # reads OPENAI_API_KEY and PINECONE_API_KEY from the .env file

INDEX_NAME = "medical-chatbot"

SYSTEM_PROMPT = (
    "You are a medical assistant for question-answering tasks. "
    "Use only the following retrieved context to answer the question. "
    "If the answer is not in the context, say that you don't know. "
    "Use three sentences maximum and keep the answer concise. "
    "This is general information, not a substitute for a doctor's advice."
    "\n\n"
    "{context}"
)

# 1. Same embedding model as the notebook, so questions and chunks live in the same vector space
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 2. Connect to the Pinecone index the notebook already filled
docsearch = PineconeVectorStore.from_existing_index(index_name=INDEX_NAME, embedding=embeddings)
retriever = docsearch.as_retriever(search_type="similarity", search_kwargs={"k": 3})

# 3. LLM and prompt
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{input}"),
])
answer_chain = prompt | llm | StrOutputParser()


def ask(question):
    """Retrieve the relevant chunks, then let the LLM answer from them."""
    docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)
    answer = answer_chain.invoke({"context": context, "input": question})
    pages = sorted({int(doc.metadata["page"]) for doc in docs if doc.metadata.get("page")})
    return answer, pages


app = Flask(__name__)


@app.route("/")
def index():
    return render_template("chat.html")


@app.route("/get", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    question = str(data.get("msg", "")).strip()
    if not question:
        return jsonify(error="Please type a question."), 400
    try:
        answer, pages = ask(question)
    except Exception as e:  # e.g. a wrong API key or no internet
        app.logger.error("Chat failed: %s", e)
        return jsonify(error="Something went wrong. Please try again."), 500
    return jsonify(answer=answer, pages=pages)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 8080)))

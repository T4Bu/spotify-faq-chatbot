# spotify_faq_chatbot.py
# FAQ chatbot for Spotify using LangChain + Claude API + ChromaDB
# Answers user questions based on a curated Spotify FAQ dataset

import os
import sys

from dotenv import load_dotenv
import pandas as pd

load_dotenv()
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_anthropic import ChatAnthropic
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

FAQ_FILE = "spotify_faq_data.csv"
CHROMA_DIR = "chroma_db"


def load_faq_data(path=FAQ_FILE):
    """Load FAQ entries from CSV and convert to LangChain documents."""
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} FAQ entries from {path}")

    docs = []
    for _, row in df.iterrows():
        content = f"Q: {row['question']}\nA: {row['answer']}"
        metadata = {"category": row["category"],
                     "question": row["question"]}
        docs.append(Document(page_content=content, metadata=metadata))

    return docs, df


def build_vector_store(docs):
    """Create or load a ChromaDB vector store from FAQ documents."""
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    # rebuild each time to keep it simple
    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=CHROMA_DIR
    )
    print(f"Built vector store with {len(docs)} documents")
    return vectorstore


def create_chain(vectorstore):
    """Set up the retrieval chain with Claude and a prompt template."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("Error: ANTHROPIC_API_KEY environment variable not set.")
        print("Set it with: export ANTHROPIC_API_KEY=your-key-here")
        sys.exit(1)

    llm = ChatAnthropic(
        model="claude-sonnet-4-20250514",
        anthropic_api_key=api_key,
        max_tokens=500,
        temperature=0.3
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )

    prompt = ChatPromptTemplate.from_template(
        """You are SpotBot, a helpful FAQ assistant for Spotify.
Answer the user's question based on the FAQ context below.
If the answer isn't in the context, say you don't have that
information and suggest visiting support.spotify.com.

Keep answers concise and friendly.

FAQ Context:
{context}

User Question: {question}

Answer:"""
    )

    return llm, retriever, prompt


def ask_question(llm, retriever, prompt, question):
    """Retrieve relevant FAQ entries and generate an answer."""
    # find the most relevant FAQ entries
    relevant_docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in relevant_docs)

    # build the prompt and get a response
    formatted = prompt.format_messages(
        context=context, question=question
    )
    response = llm.invoke(formatted)

    return response.content, relevant_docs


def main():
    print("=" * 50)
    print("  SpotBot - Spotify FAQ Chatbot")
    print("  Type 'quit' or 'exit' to stop")
    print("=" * 50)

    # load data and build vector store
    docs, df = load_faq_data()
    vectorstore = build_vector_store(docs)
    llm, retriever, prompt = create_chain(vectorstore)

    print("\nReady! Ask me anything about Spotify.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        answer, sources = ask_question(
            llm, retriever, prompt, user_input
        )
        print(f"\nSpotBot: {answer}")

        # show which FAQ entries were used
        categories = set(
            doc.metadata["category"] for doc in sources
        )
        print(f"  (Sources: {', '.join(categories)})\n")


if __name__ == "__main__":
    main()

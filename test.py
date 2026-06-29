import os
import nltk
import numpy as np
import random
from nltk import sent_tokenize
from langchain.text_splitter import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi
from neo4j import GraphDatabase
from sklearn.metrics.pairwise import cosine_similarity
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.memory import ConversationBufferMemory
from langchain.schema import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from chromadb import Client

nltk.download('punkt')

# Load text file
def load_text(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()

# Chunking
def chunk_text(text, method):
    if method == "sentence":
        return sent_tokenize(text)
    elif method == "paragraph":
        return [p.strip() for p in text.split("\n\n") if p.strip()]
    elif method == "contextual":
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        return splitter.split_text(text)
    elif method == "full":
        return [text]  # Wrap whole text in a list
    else:
        raise ValueError("Invalid chunking method.")

embeddings_model = HuggingFaceEmbeddings(
    model_name="nomic-ai/nomic-embed-text-v1",
    model_kwargs={"trust_remote_code": True}
)

# Embedding and BM25
def create_embeddings(chunks, method="nomic"):
    if method == "nomic":
        return embeddings_model.embed_documents(chunks)
    elif method == "bm25":
        tokenized_corpus = [chunk.split() for chunk in chunks]
        return BM25Okapi(tokenized_corpus)
    elif method == "combined":
        embeddings = embeddings_model.embed_documents(chunks)
        tokenized_corpus = [chunk.split() for chunk in chunks]
        return embeddings, BM25Okapi(tokenized_corpus)
    else:
        raise ValueError("Invalid embedding method.")

# Store in ChromaDB
def store_in_vectordb(chunks, embeddings, file_id):
    client = Client()
    collection_name = f"meeting_chunks_{file_id}"
    collection = client.get_or_create_collection(name=collection_name)

    for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
        emb_flat = list(map(float, emb))  # Ensure it's a list of floats
        collection.add(
            ids=[f"{file_id}_{i}"],
            documents=[chunk],
            embeddings=[emb_flat],
            metadatas=[{"file_id": file_id}]
        )

# Store in Neo4j
def store_in_graphdb(chunks, embeddings, uri, user, password, file_id):
    driver = GraphDatabase.driver(uri, auth=(user, password))
    with driver.session() as session:
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            emb_flat = list(map(float, emb))
            session.run(
                """
                CREATE (c:Chunk {id: $id, text: $text, embedding: $embedding, file_id: $file_id})
                """,
                id=f"{file_id}_{i}", text=chunk, embedding=emb_flat, file_id=file_id
            )
    driver.close()

# Retrieve from ChromaDB
def retrieve_from_vectordb(query, file_id, db_path="chroma_db"):
    vecdb = Chroma(persist_directory=db_path, embedding_function=embeddings_model)
    retriever = vecdb.as_retriever(search_kwargs={"k": 5})
    docs = retriever.get_relevant_documents(query)
    return [doc.page_content for doc in docs]

# Retrieve from Neo4j
def retrieve_from_graphdb(query, uri, user, password, file_id, top_k=5):
    query_emb = embeddings_model.embed_documents([query])[0]
    driver = GraphDatabase.driver(uri, auth=(user, password))
    with driver.session() as session:
        result = session.run(
            "MATCH (n:Chunk {file_id: $file_id}) RETURN n.text AS text, n.embedding AS embedding",
            file_id=file_id
        )
        chunks, embeddings = [], []
        for r in result:
            chunks.append(r["text"])
            embeddings.append(np.array(r["embedding"]))
    driver.close()

    sim_scores = cosine_similarity([query_emb], embeddings)[0]
    top_indices = np.argsort(sim_scores)[-top_k:][::-1]
    return [chunks[i] for i in top_indices]

# Generate a random file id
def generate_file_id():
    return str(random.randint(100000, 999999))

# === MAIN PIPELINE ===
def main():
    file_path = input("📄 Enter path to meeting transcript (.txt): ").strip()
    file_id = generate_file_id()
    print(f"🆔 Auto-generated file ID: {file_id}")

    text = load_text(file_path)

    chunk_method = input("✂️ Chunking method (sentence / paragraph / contextual / full): ").strip().lower()
    chunks = chunk_text(text, method=chunk_method)
    print(f"✅ Total chunks: {len(chunks)}")

    embed_method = input("🧠 Embedding method (nomic / bm25 / combined): ").strip().lower()
    embeddings = create_embeddings(chunks, method=embed_method)

    storage_method = input("💾 Storage method (vectordb / graphdb): ").strip().lower()

    if storage_method == "vectordb":
        vecs = embeddings[0] if embed_method == "combined" else embeddings
        store_in_vectordb(chunks, vecs, file_id)
    elif storage_method == "graphdb":
        uri = input("🔗 Neo4j URI (bolt://localhost:7687): ").strip()
        user = input("👤 Neo4j Username: ").strip()
        password = input("🔒 Neo4j Password: ").strip()
        vecs = embeddings[0] if embed_method == "combined" else embeddings
        store_in_graphdb(chunks, vecs, uri, user, password, file_id)
    else:
        print("❌ Invalid storage option.")
        return

    api_key = input("🔑 Enter your Google Generative AI API Key: ").strip()
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", api_key=api_key)
    memory = ConversationBufferMemory(return_messages=True)

    prompt_template = ChatPromptTemplate.from_messages([
        MessagesPlaceholder(variable_name="history"),
        ("system", "You are a helpful assistant answering questions based on meeting transcripts."),
        ("human", "Context:\n{context}\n\nQuestion: {question}")
    ])

    if storage_method == "graphdb":
        uri = input("🔗 Neo4j URI again: ").strip()
        user = input("👤 Neo4j Username again: ").strip()
        password = input("🔒 Neo4j Password again: ").strip()

    chain = (
        {
            "context": RunnableLambda(lambda x: "\n\n".join(
                retrieve_from_vectordb(x["question"], file_id)
                if storage_method == "vectordb"
                else retrieve_from_graphdb(x["question"], uri, user, password, file_id)
            )),
            "question": RunnablePassthrough(),
            "history": RunnableLambda(lambda _: memory.load_memory_variables({})["history"])
        }
        | prompt_template
        | llm
    )

    print("\n🤖 Start chatting with the assistant! (type 'exit' to quit)\n")

    while True:
        query = input("You: ").strip()
        if query.lower() in ["exit", "quit"]:
            print("👋 Goodbye!")
            break

        response = chain.invoke({"question": query})
        print(f"\nAssistant: {response.content}\n")
        memory.save_context({"input": query}, {"output": response.content})

if __name__ == "__main__":
    main()

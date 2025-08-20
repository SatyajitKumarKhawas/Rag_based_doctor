import os
import sys
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq


# -------------------------------
# Step 0: Load .env file
# -------------------------------
load_dotenv()  # looks for .env in current directory

# -------------------------------
# Step 1: Load PDFs and Preprocess
# -------------------------------
DATA_PATH = "data/"
DB_FAISS_PATH = "vectorstore/db_faiss"


def load_pdf_files(data_path):
    loader = DirectoryLoader(data_path, glob="*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()
    return documents


def create_chunks(extracted_data):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50
    )
    return text_splitter.split_documents(extracted_data)


def build_or_load_vectorstore():
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    if os.path.exists(DB_FAISS_PATH):
        print("[INFO] Loading existing FAISS DB...")
        return FAISS.load_local(
            DB_FAISS_PATH,
            embedding_model,
            allow_dangerous_deserialization=True,
        )
    else:
        print("[INFO] Building new FAISS DB from PDFs...")
        documents = load_pdf_files(DATA_PATH)
        text_chunks = create_chunks(documents)
        db = FAISS.from_documents(text_chunks, embedding_model)
        db.save_local(DB_FAISS_PATH)
        return db


# -------------------------------
# Step 2: Setup RetrievalQA
# -------------------------------
def set_custom_prompt():
    CUSTOM_PROMPT_TEMPLATE = """
    Use the pieces of information provided in the context to answer user's question.
    If you don't know the answer, just say that you don't know, don't try to make up an answer. 
    Only answer from the given context.

    Context: {context}
    Question: {question}

    Start the answer directly. No small talk please.
    """
    return PromptTemplate(
        template=CUSTOM_PROMPT_TEMPLATE,
        input_variables=["context", "question"],
    )


def build_qa_chain(vectorstore):
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError("❌ Missing GROQ_API_KEY. Please add it to your .env file.")

    return RetrievalQA.from_chain_type(
        llm=ChatGroq(
            model_name="meta-llama/llama-4-maverick-17b-128e-instruct",
            temperature=0.0,
            groq_api_key=groq_api_key,
        ),
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": set_custom_prompt()},
    )


# -------------------------------
# Step 3: CLI Loop
# -------------------------------
def main():
    print("=== PDF RAG Chatbot (Terminal Mode) ===")
    print("Type 'exit' to quit.\n")

    vectorstore = build_or_load_vectorstore()
    qa_chain = build_qa_chain(vectorstore)

    while True:
        query = input("\nYou: ")
        if query.lower() in ["exit", "quit", "q"]:
            print("Exiting... Bye!")
            break

        try:
            response = qa_chain.invoke({"query": query})
            print("\nBot:", response["result"])
            print("\n[Source Docs]:")
            for i, doc in enumerate(response["source_documents"], start=1):
                print(f"{i}. {doc.metadata.get('source', 'Unknown')}")

        except Exception as e:
            print(f"[ERROR] {str(e)}")


if __name__ == "__main__":
    main()

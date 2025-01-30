from fastapi import FastAPI, HTTPException, Query
import ollama
import chromadb
import re
import os
import fitz  # PyMuPDF
import pandas as pd

app = FastAPI()

# Initialize ChromaDB collection
client = chromadb.Client()
collection = client.get_or_create_collection(name="my_database")

def extract_text_from_pdfs_in_directory(directory_path):
    """
    Extracts text from all PDFs in a directory and cleans it.
    """
    all_texts = {}
    unwanted_pattern = (
        r"(TASNİF DIŞI\s*TÜBİTAK - BİLGEM - YTE\s*ÜTS PROJESİ\s*KULLANICI KILAVUZU\s*TASNİF DIŞI\s*"
        r"Rev\. No: \d+\s*Tarih: \d{2}\.\d{2}\.\d{4}\s*UTS-PRJ-KullaniciKilavuzu\s*\d+)"
    )

    if not os.path.isdir(directory_path):
        raise FileNotFoundError(f"Directory {directory_path} does not exist!")

    for filename in os.listdir(directory_path):
        if filename.endswith(".pdf"):
            pdf_path = os.path.join(directory_path, filename)
            document_text = ""
            try:
                with fitz.open(pdf_path) as pdf:
                    for page in pdf:
                        text = page.get_text()
                        cleaned_text = re.sub(unwanted_pattern, '', text, flags=re.MULTILINE)
                        document_text += cleaned_text

                if document_text.strip():
                    all_texts[filename] = document_text
            except Exception as e:
                print(f"Error processing {filename}: {e}")
    return all_texts

def load_csv_as_dict(csv_file_path):
    """ Loads CSV as a dictionary mapping 'instruction' to 'output'. """
    if not os.path.exists(csv_file_path):
        raise FileNotFoundError(f"CSV file {csv_file_path} not found!")

    df = pd.read_csv(csv_file_path)
    if 'instruction' not in df.columns or 'output' not in df.columns:
        raise ValueError("CSV file must have 'instruction' and 'output' columns!")

    return df.set_index('instruction')['output'].to_dict()

def add_faqs_to_collection(faq_dict):
    """ Embeds FAQ data into ChromaDB collection. """
    for instruction, output in faq_dict.items():
        faq_text = f"Instruction: {instruction}\nOutput: {output}"
        response = ollama.embeddings(model="mxbai-embed-large", prompt=faq_text)
        embedding = response.get("embedding")
        if embedding:
            collection.add(ids=[instruction], embeddings=[embedding], documents=[faq_text])

def add_embeddings_to_collection(texts):
    """ Embeds extracted PDF texts into ChromaDB collection. """
    for doc_id, document_text in texts.items():
        response = ollama.embeddings(model="mxbai-embed-large", prompt=document_text)
        embedding = response.get("embedding")
        if embedding:
            collection.add(ids=[doc_id], embeddings=[embedding], documents=[document_text])

def generate_response(user_query):
    """ Generates a response using ChromaDB and LLM. """
    query_embedding = ollama.embeddings(prompt=user_query, model="mxbai-embed-large")
    results = collection.query(query_embeddings=[query_embedding.get("embedding")], n_results=1)

    if results and results['documents']:
        data = results['documents'][0]
        output = ollama.generate(
            model="llama3",
            prompt=f"Using this data: {data}. Respond concisely in Turkish: {user_query}"
        )
        return output.get('response', "Bir sorun oluştu, tekrar deneyiniz.")
    else:
        return "Üzgünüm, bu konuda yardımcı olamıyorum."

@app.post("/initialize")
def initialize_data(csv_file_path: str, pdf_directory: str):
    """ Initializes ChromaDB with data from PDFs and CSV. """
    try:
        pdf_texts = extract_text_from_pdfs_in_directory(pdf_directory)
        if pdf_texts:
            add_embeddings_to_collection(pdf_texts)

        faq_dict = load_csv_as_dict(csv_file_path)
        if faq_dict:
            add_faqs_to_collection(faq_dict)
        return {"message": "Database initialized successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/query")
def query_model(user_query: str = Query(..., description="Enter your query")):
    """ Queries the model and returns a response. """
    return {"response": generate_response(user_query)}
#uvicorn main:app --host 0.0.0.0 --port 8000 --reload


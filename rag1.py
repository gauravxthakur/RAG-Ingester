import os
from dotenv import load_dotenv

# Imports for data preparation and vector storage
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_community.document_loaders import PyPDFLoader # <-- New Import

# Imports for Pinecone initialization
import pinecone

# Load environment variables
load_dotenv()

# --- Configuration ---

# NOTE: PINECONE_API_KEY must be set in your .env file
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

# IMPORTANT: Specify the path to your PDF file here
PDF_FILE_PATH = "gauravresume.pdf" 

index_name = "pdf-rag-index" # Name of your Pinecone index

# --- Ingestion Pipeline ---

print("--- Starting PDF Ingestion Process ---")

# 1. Load the PDF document
try:
    print(f"Loading document from: {PDF_FILE_PATH}")
    loader = PyPDFLoader(PDF_FILE_PATH)
    # Load and combine the text content from all pages
    all_pages = loader.load()
except Exception as e:
    print(f"Error loading PDF: {e}")
    print("Please ensure the file path is correct and the PDF is valid.")
    exit()

# 2. Split the document into chunks
print("Splitting text into chunks...")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
# Use the documents loaded directly from the PDF loader
documents = text_splitter.split_documents(all_pages)

# 3. Generate embeddings using a free, local HuggingFace model
print("Initializing local embedding model (all-MiniLM-L6-v2)...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# 4. Set up Pinecone (vector db) and upload documents
print(f"Connecting to Pinecone index: {index_name} and uploading {len(documents)} vectors...")
pinecone_vector_store = PineconeVectorStore.from_documents(
    documents, embeddings, index_name=index_name
)

print("--- Ingestion Complete! ✅ ---")
print(f"Vectors uploaded to Pinecone index: {index_name}")
print("You can now connect Langflow to this index using the Pinecone component.")
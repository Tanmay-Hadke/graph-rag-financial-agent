import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings

# Load the keys immediately when this module is imported anywhere
load_dotenv()

# 1. Groq: Blazing fast reasoning for CrewAI agents (Free Tier)
groq_llm = ChatGroq(
    model_name="llama-3.3-70b-versatile",
    temperature=0.1,
    max_retries=2
)

# 2. Google AI Studio: Massive 1M context window for extraction (Free Tier)
gemini_llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash-latest",
    temperature=0.0
)

# 3. Local Embeddings: Zero API cost for vectorizing chunks
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
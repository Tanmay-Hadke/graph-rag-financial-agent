import os
from typing import Optional
from pydantic import BaseModel, Field
from neo4j import GraphDatabase
from supabase import create_client, Client
from llm_config import groq_llm, embeddings

# 1. Database Connections
graph_driver = GraphDatabase.driver(
    os.getenv("NEO4J_URI"),
    auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD"))
)

supabase: Client = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_KEY")
)

# 2. Define the Pydantic Schema for Entity Extraction
class SearchFilters(BaseModel):
    merchant_name: Optional[str] = Field(
        default=None, 
        description="The name of the merchant involved, if mentioned (e.g., 'Merchant X', 'Merchant Y')."
    )
    min_amount: Optional[float] = Field(
        default=None, 
        description="The minimum dollar amount mentioned, if any."
    )

# Bind the schema to Gemini 1.5 Flash for rapid structured output
extraction_chain = groq_llm.with_structured_output(SearchFilters)

def retrieve_graph_rag(query: str) -> str:
    """
    The core Graph-RAG engine: Extracts entities -> Queries Graph -> Fetches Vector Text
    """
    print(f"\n[Retrieval Step 1] Extracting entities with Gemini from query: '{query}'")
    try:
        filters = extraction_chain.invoke(query)
        print(f"  -> Extracted: {filters.model_dump()}")
    except Exception as e:
        print(f"  -> Extraction failed, falling back to unstructured. ({e})")
        filters = SearchFilters()

    # 3. Dynamic Cypher Query Generation
    cypher_query = "MATCH (t:Transaction)"
    where_clauses = []
    params = {}
    
    if filters.merchant_name:
        cypher_query += "-[:PROCESSED_BY]->(m:Merchant)"
        where_clauses.append("m.name = $merchant_name")
        params["merchant_name"] = filters.merchant_name
        
    if filters.min_amount:
        where_clauses.append("t.amount >= $min_amount")
        params["min_amount"] = filters.min_amount
        
    tx_ids = []
    if where_clauses:
        cypher_query += " WHERE " + " AND ".join(where_clauses)
        cypher_query += " RETURN t.id AS transaction_id"
        
        print("[Retrieval Step 2] Traversing Neo4j Graph for subgraphs...")
        with graph_driver.session() as session:
            result = session.run(cypher_query, **params)
            tx_ids = [record["transaction_id"] for record in result]
        print(f"  -> Found exact graph matches: {tx_ids}")
    else:
        print("  -> No graph entities detected in query.")

    # 4. Vector Context Retrieval
    if tx_ids:
        print("[Retrieval Step 3] Pulling full text chunks from Supabase by ID...")
        response = (
            supabase.table("disputes")
            .select("id, content")
            .in_("id", tx_ids)
            .execute()
        )
        
        # Combine the text chunks into a single context block
        texts = [f"Transaction {row['id']}: {row['content']}" for row in response.data]
        final_context = "\n\n".join(texts)
        print(f"  -> Retrieved {len(texts)} document chunks for LLM grounding.")
        return final_context
        
    print("[Retrieval Step 3] Graph returned empty. No supporting context available.")
    return "No transactions matching these parameters were found in the database."
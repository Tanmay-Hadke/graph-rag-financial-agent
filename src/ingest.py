import csv
import os
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from llm_config import embeddings
from databases import graph_driver, supabase

load_dotenv()

def ingest_to_supabase(row, vector):
    """Inserts raw text and embeddings into Supabase pgvector."""
    try:
        payload = {
            "id": row["transaction_id"],
            "content": row["customer_narrative"],
            "embedding": vector,
            "metadata": {
                "customer_id": row["customer_id"],
                "merchant_name": row["merchant_name"],
                "amount": float(row["amount"]),
                "dispute_date": row["dispute_date"],
                "dispute_reason": row["dispute_reason"]
            }
        }
        supabase.table("disputes").upsert(payload).execute()
        print(f"[Supabase] Successfully ingested {row['transaction_id']}")
    except Exception as e:
        print(f"[Supabase Error] Failed on {row['transaction_id']}: {e}")

def ingest_to_neo4j(row):
    """Inserts clean entity nodes and relationships into Neo4j Aura."""
    # Cypher is the declarative graph query language used by Neo4j
    cypher_query = """
    MERGE (c:Customer {id: $customer_id})
    ON CREATE SET c.name = $customer_name
    
    MERGE (m:Merchant {name: $merchant_name})
    
    MERGE (t:Transaction {id: $transaction_id})
    SET t.amount = toFloat($amount),
        t.date = date($dispute_date),
        t.reason = $dispute_reason
        
    MERGE (c)-[:MADE]->(t)
    MERGE (t)-[:PROCESSED_BY]->(m)
    """
    try:
        with graph_driver.session() as session:
            session.run(
                cypher_query,
                customer_id=row["customer_id"],
                customer_name=row["customer_name"],
                merchant_name=row["merchant_name"],
                transaction_id=row["transaction_id"],
                amount=row["amount"],
                dispute_date=row["dispute_date"],
                dispute_reason=row["dispute_reason"]
            )
        print(f"[Neo4j] Successfully structuralized {row['transaction_id']}")
    except Exception as e:
        print(f"[Neo4j Error] Failed on {row['transaction_id']}: {e}")

def process_row(row):
    """Generates embedding once, then runs cross-database updates concurrently."""
    print(f"Processing {row['transaction_id']}...")
    
    # Calculate embedding using local HuggingFace MiniLM model
    vector = embeddings.embed_query(row["customer_narrative"])
    
    # Concurrently dispatch to both cloud engines
    with ThreadPoolExecutor(max_workers=2) as executor:
        executor.submit(ingest_to_supabase, row, vector)
        executor.submit(ingest_to_neo4j, row)

def run_pipeline():
    csv_path = os.path.join(os.path.dirname(__file__), "../data/dispute_logs.csv")
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Could not locate dispute_logs.csv at {csv_path}")
        
    with open(csv_path, mode="r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            process_row(row)
            
    print("\n=== INGESTION COMPLETE: Graph-RAG Datastores Synchronized ===")

if __name__ == "__main__":
    run_pipeline()
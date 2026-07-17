# Graph-RAG Financial Intelligence Agent

A multi-agent financial compliance system utilizing a dual-retrieval Graph-RAG framework to analyze unstructured transaction disputes. Built entirely on free-tier infrastructure.

## 🧠 Architecture Overview
This system combines vector retrieval, knowledge graphs, and LLMOps observability with a human-in-the-loop approval gate.
* **Orchestration:** LangGraph (State machine management)
* **Agents:** CrewAI (Specialized compliance validation)
* **LLMs:** Llama 3.3 70B via Groq (Reasoning) & LiteLLM (Routing)
* **Databases:** Neo4j Aura (Graph) & Supabase pgvector (Vector)
* **Observability:** MLflow (Local tracing and hallucination tracking)

## ⚙️ The Pipeline
1. **Dual Ingestion:** Concurrently structuralizes entities into Neo4j via dynamic Cypher queries while embedding semantic text chunks into Supabase.
2. **Hybrid Retrieval:** Extracts strict entities (merchants, amounts) to traverse the graph, then pulls supporting unstructured text from the vector database for 100% precision grounding.
3. **Multi-Agent Validation:** A dedicated CrewAI 'Compliance Analyst' cross-examines the generated output against retrieved context to flag hallucinated monetary values or exposed PII before human sign-off.

## 🚀 Quickstart
1. Clone the repository and install dependencies: `pip install -r requirements.txt`
2. Configure your `.env` with Groq, Neo4j, and Supabase credentials.
3. Ingest the data: `python src/ingest.py`
4. Run the Graph-RAG agent: `python src/graph_workflow.py`
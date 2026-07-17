# 🧠 Graph-RAG Financial Intelligence Agent

**A multi-agent, human-supervised compliance system that reasons over financial disputes using a dual-retrieval Graph-RAG architecture — built entirely on free-tier infrastructure.**

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white">
  <img alt="LangGraph" src="https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C">
  <img alt="CrewAI" src="https://img.shields.io/badge/Agents-CrewAI-FF6B35">
  <img alt="Neo4j" src="https://img.shields.io/badge/Graph-Neo4j%20Aura-008CC1?logo=neo4j&logoColor=white">
  <img alt="Supabase" src="https://img.shields.io/badge/Vector-Supabase%20pgvector-3ECF8E?logo=supabase&logoColor=white">
  <img alt="Groq" src="https://img.shields.io/badge/LLM-Llama%203.3%2070B%20on%20Groq-F55036">
  <img alt="MLflow" src="https://img.shields.io/badge/Observability-MLflow-0194E2">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-lightgrey">
</p>

---

## 📖 Overview

When a customer disputes a transaction, the evidence is scattered across two very different shapes of data:

- **Structured facts** — who paid whom, how much, when, through which merchant category. This is naturally a **graph**: entities connected by relationships.
- **Unstructured narrative** — support tickets, dispute notes, merchant descriptions, policy text. This is naturally **text**, best searched by meaning rather than keyword.

A compliance analyst answering "was this transaction fraudulent?" needs *both* — the hard facts **and** the surrounding context — and needs the answer to be traceable, not hallucinated.

This project builds that analyst as a software system: a **Graph-RAG pipeline** wrapped in a **state machine**, staffed by a **multi-agent crew**, watched by an **LLMOps observability layer**, gated by a **human approval step**, and constrained by **Responsible AI guardrails**.

The sections below walk through every core concept behind the system, mapped directly onto this repository's actual components.

```
Orchestration : LangGraph        (state machine)
Agents        : CrewAI           (Compliance Analyst crew)
LLMs          : Llama 3.3 70B via Groq  +  LiteLLM (routing)
Databases     : Neo4j Aura (graph)  +  Supabase pgvector (vector)
Observability : MLflow (local tracing, hallucination tracking)
```

---

## 📑 Table of Contents

1. [System Architecture](#-system-architecture)
2. [Core Concepts](#-core-concepts)
   - [1. Knowledge Graphs](#1-knowledge-graphs)
   - [2. Vector Databases](#2-vector-databases)
   - [3. Semantic Embeddings](#3-semantic-embeddings)
   - [4. Graph-RAG](#4-graph-rag)
   - [5. Hybrid Retrieval](#5-hybrid-retrieval)
   - [6. State Machines](#6-state-machines)
   - [7. Multi-Agent Systems](#7-multi-agent-systems)
   - [8. LLMOps](#8-llmops)
   - [9. Human-in-the-Loop (HITL)](#9-human-in-the-loop-hitl)
   - [10. Responsible AI Guardrails](#10-responsible-ai-guardrails)
3. [End-to-End Pipeline](#-end-to-end-pipeline)
4. [Tech Stack](#-tech-stack)
5. [Quickstart](#-quickstart)
6. [Project Structure](#-project-structure)
7. [Limitations & Roadmap](#-limitations--roadmap)

---

## 🏗 System Architecture

```mermaid
flowchart TB
    subgraph Ingestion["① Dual Ingestion"]
        A[Raw Dispute Data] --> B[Entity Extraction]
        B --> C[(Neo4j Aura<br/>Knowledge Graph)]
        A --> D[Semantic Chunking]
        D --> E[Embedding Model]
        E --> F[(Supabase pgvector<br/>Vector Store)]
    end

    subgraph Retrieval["② Hybrid Retrieval"]
        G[Incoming Query] --> H[Entity Recognizer]
        H --> C
        G --> I[Query Embedding]
        I --> F
        C --> J[Structured Facts]
        F --> K[Contextual Passages]
        J --> L[Fused Context]
        K --> L
    end

    subgraph Agents["③ Multi-Agent Validation"]
        L --> M[Reasoning Agent<br/>Llama 3.3 70B / Groq]
        M --> N[Compliance Analyst Agent<br/>CrewAI]
        N -->|flags hallucination / PII| M
        N -->|clean| O{Human Review Gate}
    end

    O -->|Approve| P[✅ Final Decision]
    O -->|Reject| Q[🔁 Escalate / Re-run]

    R[(MLflow<br/>Tracing + Guardrail Logs)] -.observes.-> H
    R -.observes.-> I
    R -.observes.-> M
    R -.observes.-> N
```

---

## 🧩 Core Concepts

### 1. Knowledge Graphs

A **knowledge graph** stores information as *entities* (nodes) and *relationships* (edges) instead of rows in a table. In this project, **Neo4j Aura** holds entities like `Customer`, `Merchant`, `Transaction`, and `Dispute`, connected by relationships such as `MADE_PAYMENT_TO`, `FLAGGED_BY`, or `DISPUTED_IN`.

Why it matters here: fraud and compliance questions are rarely about one row of data — they're about *paths*. "Has this customer disputed transactions with this merchant before?" is a graph traversal, not a `WHERE` clause.

```mermaid
graph LR
    Cust[Customer: A. Sharma] -->|MADE_PAYMENT_TO| Merch[Merchant: QuickMart]
    Cust -->|FILED| Disp[Dispute #4471]
    Disp -->|CONCERNS| Txn[Transaction ₹4,200]
    Txn -->|PROCESSED_BY| Merch
    Disp -->|FLAGGED_BY| Rule[Rule: Duplicate Charge]
```

Ingestion writes into this graph via **dynamic Cypher queries** generated per record, so new entity types don't require a schema migration.

---

### 2. Vector Databases

A **vector database** stores data as high-dimensional numeric vectors and retrieves by *similarity* rather than exact match. Here, **Supabase pgvector** (Postgres + the `pgvector` extension) holds embeddings of unstructured dispute text — support notes, merchant descriptions, policy excerpts.

Why it matters here: a customer's free-text complaint ("the seller charged me twice by mistake") won't match a keyword search for "duplicate transaction," but it *will* match on semantic similarity.

```mermaid
flowchart LR
    T["'They charged me twice for the same order'"] --> Emb[Embedding Model]
    Emb --> V["[0.12, -0.87, 0.44, ... ]"]
    V --> Search[Cosine Similarity Search]
    Search --> R1["'Duplicate billing detected on order #88213'"]
    Search --> R2["'Customer reported double charge, refund issued'"]
```

---

### 3. Semantic Embeddings

**Embeddings** are the numeric vectors that make similarity search possible — a piece of text is mapped to a point in vector space such that meaning-similar texts land near each other, regardless of exact wording.

In this pipeline, every unstructured chunk ingested alongside the graph is embedded once and stored in Supabase; every incoming query is embedded the same way at retrieval time, so the two can be compared directly.

```mermaid
flowchart LR
    subgraph "Embedding Space (simplified to 2D)"
    A(("double charge"))
    B(("duplicate billing"))
    C(("charged twice"))
    D(("account login issue"))
    end
    A -.close.- B
    B -.close.- C
    A -.far.- D
```

---

### 4. Graph-RAG

**Retrieval-Augmented Generation (RAG)** grounds an LLM's answer in retrieved evidence instead of relying purely on its parametric memory. **Graph-RAG** extends this by retrieving from *both* a knowledge graph and a vector store, so the model reasons over structured facts and unstructured narrative in the same pass.

This is the architectural spine of the project: the graph supplies precise entities and relationships (amounts, dates, parties), while the vector store supplies the supporting context (why the dispute was raised, what the merchant said). The LLM's final answer must be traceable to both sources.

```mermaid
sequenceDiagram
    participant U as Query
    participant G as Neo4j (Graph)
    participant V as pgvector (Vector)
    participant L as LLM (Llama 3.3 70B)

    U->>G: Traverse entities (merchant, amount, dates)
    G-->>U: Structured facts
    U->>V: Semantic search on dispute text
    V-->>U: Supporting passages
    U->>L: Facts + Passages + Question
    L-->>U: Grounded answer with citations
```

---

### 5. Hybrid Retrieval

**Hybrid retrieval** combines two retrieval strategies to get the strengths of both. Here it's implemented as:

1. **Strict entity extraction** — pull hard values (merchant name, transaction amount, dates) directly from the query and use them to traverse the graph deterministically.
2. **Semantic vector search** — pull the unstructured passages most relevant to the query's *meaning*.

The two result sets are fused into a single grounding context before generation. The stated design goal in this project is **100% precision grounding**: numeric and entity facts come from the graph (exact), while narrative context comes from the vector store (relevant) — the LLM is never left to "recall" a number from memory.

```mermaid
flowchart TB
    Q[Query: 'Is dispute #4471 a duplicate charge?'] --> Split{Decompose}
    Split --> E[Entities: dispute_id=4471]
    Split --> S[Semantic intent: duplicate charge]
    E --> GraphLookup[Graph Traversal → exact facts]
    S --> VectorLookup[Vector Search → context passages]
    GraphLookup --> Fuse[Fused Context]
    VectorLookup --> Fuse
    Fuse --> Gen[LLM Generation]
```

---

### 6. State Machines

A **state machine** models a workflow as a fixed set of states and explicit transitions between them, instead of a single unbroken script. This project uses **LangGraph** to define the pipeline as a graph of nodes (ingest → retrieve → reason → validate → human-gate → resolve), so control flow is explicit, inspectable, and resumable at any node.

```mermaid
stateDiagram-v2
    [*] --> Ingesting
    Ingesting --> Retrieving
    Retrieving --> Reasoning
    Reasoning --> ComplianceCheck
    ComplianceCheck --> Reasoning: hallucination / PII flagged
    ComplianceCheck --> HumanReview: clean output
    HumanReview --> Approved: sign-off
    HumanReview --> Escalated: rejected
    Approved --> [*]
    Escalated --> Reasoning
```

Why a state machine instead of a linear chain: compliance workflows need loops (re-check on a flag), branches (approve vs. escalate), and clear audit points — all of which a simple prompt chain can't express cleanly.

---

### 7. Multi-Agent Systems

A **multi-agent system** splits a task across multiple specialized LLM-driven roles instead of one generalist prompt doing everything. This project uses **CrewAI** to define a small crew:

| Agent | Responsibility |
|---|---|
| **Reasoning Agent** (Llama 3.3 70B via Groq) | Synthesizes the fused Graph-RAG context into a draft answer/decision |
| **Compliance Analyst Agent** (CrewAI) | Cross-examines the draft against the *retrieved* context specifically — checking for hallucinated monetary values or exposed PII |

The Compliance Analyst's whole job is adversarial: it doesn't generate new answers, it interrogates the Reasoning Agent's output line by line against the evidence that was actually retrieved.

```mermaid
flowchart LR
    Draft[Draft Answer] --> CA[Compliance Analyst Agent]
    Context[(Retrieved Graph + Vector Context)] --> CA
    CA -->|"amount doesn't match graph"| Reject[Send back for revision]
    CA -->|"PII detected in output"| Redact[Flag for redaction]
    CA -->|passes checks| Pass[Forward to Human Review]
```

---

### 8. LLMOps

**LLMOps** is the operational discipline around LLM-based systems: tracing every call, logging inputs/outputs, tracking cost and latency, and — critically for RAG systems — measuring hallucination rate over time. This project uses **MLflow**, run locally, as the observability backbone.

What gets traced:
- Every retrieval call (which entities were pulled from Neo4j, which passages from pgvector)
- Every LLM generation (prompt, response, model, latency)
- Every Compliance Analyst verdict (pass/flag, and why)

```mermaid
flowchart TB
    subgraph Pipeline
    R[Retrieval] --> Gen[Generation] --> V[Validation]
    end
    R -.log.-> M[(MLflow Tracking Store)]
    Gen -.log.-> M
    V -.log.-> M
    M --> Dash[Local Dashboard:<br/>latency, cost, hallucination flags]
```

Without this layer, "is the agent getting better or worse over time" is a guess. With it, it's a queryable metric.

---

### 9. Human-in-the-Loop (HITL)

**Human-in-the-loop** means the system pauses for explicit human sign-off before a consequential action is finalized — the AI proposes, a person disposes. In a financial compliance context this isn't optional polish; it's the difference between an assistive tool and an unsupervised decision-maker.

In this pipeline, the LangGraph state machine has a dedicated `HumanReview` node: once the Compliance Analyst agent passes an output, it does **not** auto-resolve the dispute. It waits at a gate for a human approver, and only an explicit approval transitions the state machine to `Approved`.

```mermaid
sequenceDiagram
    participant Sys as Pipeline
    participant H as Human Reviewer

    Sys->>Sys: Compliance check passes
    Sys->>H: Present draft + evidence + flags
    H-->>Sys: Approve / Reject / Request changes
    alt Approved
        Sys->>Sys: Finalize decision
    else Rejected
        Sys->>Sys: Escalate / re-run reasoning
    end
```

---

### 10. Responsible AI Guardrails

**Guardrails** are the checks that constrain what an AI system is allowed to output, independent of whether the underlying model "wants" to say it. In this project, guardrails show up at two layers:

- **Grounding guardrail**: the hybrid retrieval design (Concept 5) is itself a guardrail — numeric facts are required to come from the graph, not be generated by the LLM, which structurally limits one whole class of hallucination.
- **Compliance guardrail**: the Compliance Analyst agent (Concept 7) explicitly screens every draft output for two failure modes before it can proceed:
  - **Hallucinated monetary values** — numbers in the answer that don't trace back to the retrieved graph facts.
  - **Exposed PII** — customer or account details that shouldn't appear in the final output.

```mermaid
flowchart TB
    Out[Draft Output] --> Check1{Monetary values<br/>match graph facts?}
    Out --> Check2{Any PII<br/>present?}
    Check1 -->|No| Block1[❌ Block — send back]
    Check2 -->|Yes| Block2[❌ Block — redact]
    Check1 -->|Yes| Pass1[✅]
    Check2 -->|No| Pass2[✅]
    Pass1 --> Gate[Proceed to Human Review]
    Pass2 --> Gate
```

Guardrails here are deliberately layered *before* the human reviewer — the human should be approving a clean, pre-screened decision, not doing the Compliance Analyst's job manually.

---

## ⚙️ End-to-End Pipeline

1. **Dual Ingestion** — Raw dispute records are processed concurrently: entities are structuralized into Neo4j via dynamically generated Cypher, while the accompanying free text is chunked and embedded into Supabase pgvector.
2. **Hybrid Retrieval** — An incoming query is decomposed into strict entities (traversed in the graph) and semantic intent (searched in the vector store); results are fused into one grounding context.
3. **Multi-Agent Validation** — The Reasoning Agent drafts an answer from the fused context; the Compliance Analyst agent cross-examines it against that same context for hallucinated figures or exposed PII.
4. **Human Sign-Off** — A validated draft is presented to a human reviewer at an explicit LangGraph gate; only human approval finalizes the decision.
5. **Observability** — Every step above is traced through MLflow for auditability and hallucination-rate tracking over time.

---

## 🛠 Tech Stack

| Layer | Technology | Role |
|---|---|---|
| Orchestration | **LangGraph** | State machine defining the pipeline's nodes and transitions |
| Agents | **CrewAI** | Specialized Compliance Analyst agent for output validation |
| LLM | **Llama 3.3 70B** (via **Groq**) | Core reasoning / generation |
| Routing | **LiteLLM** | Unified LLM call interface / routing |
| Graph DB | **Neo4j Aura** | Structured entities and relationships |
| Vector DB | **Supabase pgvector** | Semantic embeddings of unstructured text |
| Observability | **MLflow** | Local tracing and hallucination tracking |

---

## 🚀 Quickstart

```bash
# 1. Clone the repository
git clone https://github.com/Tanmay-Hadke/graph-rag-financial-agent.git
cd graph-rag-financial-agent

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
# Create a .env file with your Groq, Neo4j, and Supabase credentials

# 4. Ingest the data (populates Neo4j + Supabase)
python src/ingest.py

# 5. Run the Graph-RAG agent
python src/graph_workflow.py
```

---

## 📂 Project Structure

```
graph-rag-financial-agent/
├── data/                # Source dispute/transaction data
├── src/
│   ├── ingest.py        # Dual ingestion: Neo4j + Supabase
│   └── graph_workflow.py# LangGraph state machine entry point
├── requirements.txt
└── README.md
```

---

## 🗺 Limitations & Roadmap

- Currently built on free-tier infrastructure (Groq, Neo4j Aura free tier, Supabase free tier) — throughput and concurrency are limited by design.
- Human review is currently a manual gate; a lightweight review UI would make the HITL step more usable in practice.
- MLflow tracing is local-only; a hosted tracking store would be needed for team-wide observability.
- Guardrail checks currently cover monetary hallucination and PII exposure — extending to policy-violation detection would strengthen the compliance layer further.

---

<p align="center"><i>Built by Tanmay Hadke — combining knowledge graphs, vector retrieval, and multi-agent validation into one auditable, human-supervised financial compliance pipeline.</i></p>
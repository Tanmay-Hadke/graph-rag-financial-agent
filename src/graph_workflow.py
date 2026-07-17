import mlflow
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from llm_config import groq_llm
from databases import retrieve_graph_rag
from compliance_crew import run_compliance_check


memory = MemorySaver()
# 1. Define the State
class AgentState(TypedDict):
    query: str
    context: str
    draft_answer: str
    compliance_verdict: str
    final_output: str

# 2. Define the Nodes
def retrieve_node(state: AgentState):
    context = retrieve_graph_rag(state["query"])
    return {"context": context}

def generate_node(state: AgentState):
    prompt = f"Answer the query based on the context.\nQuery: {state['query']}\nContext: {state['context']}"
    draft = groq_llm.invoke(prompt).content
    return {"draft_answer": draft}

def crewai_compliance_node(state: AgentState):
    # Trigger the CrewAI agent from within LangGraph
    verdict = run_compliance_check(state["draft_answer"], state["context"])
    return {"compliance_verdict": verdict.raw}

def human_approval_gate(state: AgentState):
    # This node acts as a passthrough; LangGraph will pause BEFORE executing it
    return {"final_output": state["draft_answer"]}

# 3. Build the Graph
workflow = StateGraph(AgentState)

workflow.add_node("retrieve", retrieve_node)
workflow.add_node("generate", generate_node)
workflow.add_node("compliance", crewai_compliance_node)
workflow.add_node("human_gate", human_approval_gate)

workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", "compliance")
workflow.add_edge("compliance", "human_gate")
workflow.add_edge("human_gate", END)

# Compile with the human-in-the-loop pause
app = workflow.compile(
    checkpointer=memory, 
    interrupt_before=["human_gate"]
)

# 4. Execute with MLflow Tracking
if __name__ == "__main__":
    # Point MLflow to a local SQLite database (Free)
    mlflow.set_tracking_uri("sqlite:///mlruns.db")
    mlflow.set_experiment("Graph-RAG-Fintech")
    
    with mlflow.start_run():
        inputs = {"query": "Show all disputes over $500 linked to Merchant X"}
        
        # 1. Define the thread ID for the checkpointer memory
        config = {"configurable": {"thread_id": "1"}}
        
        mlflow.log_param("query", inputs["query"])
        
        print("--- RUNNING GRAPH-RAG ---")
        
        # 2. Pass the config into the stream
        for output in app.stream(inputs, config=config):
            print(output)
            
        print("\n--- GRAPH PAUSED FOR HUMAN APPROVAL ---")
        
        # 3. Retrieve the state using that exact same thread ID
        final_state = app.get_state(config)
        print("Verdict from CrewAI:", final_state.values.get("compliance_verdict"))
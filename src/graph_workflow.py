import json
import time
import mlflow
from typing import TypedDict
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

# Local imports
from databases import retrieve_graph_rag
from compliance_crew import run_compliance_check
from llm_config import groq_llm

# 1. Define the Agent State
class AgentState(TypedDict):
    query: str
    context: str
    draft_answer: str
    confidence_score: float
    compliance_verdict: str
    final_output: str

# 2. Define the Nodes
def retrieval_node(state: AgentState):
    context = retrieve_graph_rag(state["query"])
    return {"context": context}

def generation_node(state: AgentState):
    prompt = f"Using this context: {state['context']}\nAnswer this query: {state['query']}"
    draft = groq_llm.invoke(prompt).content
    return {"draft_answer": draft}

def hallucination_check_node(state: AgentState):
    prompt = f"""
    You are a strict grading system. Evaluate this draft answer against the context.
    Context: {state['context']}
    Draft Answer: {state['draft_answer']}
    
    Return ONLY a valid JSON object with a single key 'confidence_score' containing a float between 0.0 and 1.0 representing how well the context supports the draft.
    """
    response = groq_llm.invoke(prompt).content
    try:
        clean_json = response.replace("```json", "").replace("```", "").strip()
        score = float(json.loads(clean_json).get("confidence_score", 0.0))
    except Exception:
        score = 0.0
        
    return {"confidence_score": score}

def crewai_compliance_node(state: AgentState):
    verdict = run_compliance_check(state["draft_answer"], state["context"])
    return {"compliance_verdict": verdict}

# 3. Build the LangGraph State Machine
workflow = StateGraph(AgentState)

workflow.add_node("retrieve", retrieval_node)
workflow.add_node("generate", generation_node)
workflow.add_node("hallucination", hallucination_check_node)
workflow.add_node("compliance", crewai_compliance_node)

workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", "hallucination")
workflow.add_edge("hallucination", "compliance")
workflow.add_edge("compliance", END)

# Initialize memory to save state between pauses
memory = MemorySaver()

# Compile with the human-in-the-loop pause and the checkpointer
app = workflow.compile(
    checkpointer=memory, 
    interrupt_before=["compliance"]
)

if __name__ == "__main__":
    mlflow.set_tracking_uri("sqlite:///mlruns.db")
    mlflow.set_experiment("Graph-RAG-Fintech")
    
    with mlflow.start_run():
        inputs = {"query": "Show all disputes over $500 linked to Merchant X"}
        config = {"configurable": {"thread_id": "1"}}
        
        mlflow.log_param("query", inputs["query"])
        
        print("--- RUNNING GRAPH-RAG ---")
        for output in app.stream(inputs, config=config):
            print(output)
            
        print("\n--- 🛑 GRAPH PAUSED FOR HUMAN APPROVAL ---")
        
        # 1. Fetch the current state at the breakpoint
        current_state = app.get_state(config).values
        print(f"\nAI Draft: {current_state.get('draft_answer')}")
        print(f"Hallucination Confidence Score: {current_state.get('confidence_score')}")
        
        # 2. Real HITL Terminal Prompt
        user_input = input("\nDo you approve this draft? (yes/no/edit): ").strip().lower()
        
        if user_input == "yes":
            print("\n✅ Approved. Resuming workflow to Compliance Agent...")
            for output in app.stream(None, config=config):
                pass
            
            completed_state = app.get_state(config).values
            print("\nVerdict from CrewAI:", completed_state.get("compliance_verdict"))
            
        elif user_input == "edit":
            print("\n⚠️ Initiating manual override.")
            new_draft = input("Enter your revised draft answer: ")
            
            # 3. Update LangGraph's memory with the human's manual edits
            app.update_state(config, {"draft_answer": new_draft})
            
            print("\n🔄 Memory state updated! Resuming workflow to Compliance Agent...")
            for output in app.stream(None, config=config):
                pass
                
            completed_state = app.get_state(config).values
            print("\nVerdict from CrewAI:", completed_state.get("compliance_verdict"))
            
        else:
            print("\n❌ Workflow aborted by human. Compliance check cancelled.")
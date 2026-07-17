import time
import mlflow
from graph_workflow import app

# A small test set of queries to benchmark the system
test_suite = [
    "Show all disputes over $500 linked to Merchant X",
    "Find any unauthorized charges under $100",
    "What disputes involve Merchant Z in September?"
]

def run_evaluation():
    mlflow.set_tracking_uri("sqlite:///mlruns.db")
    mlflow.set_experiment("Graph-RAG-Eval-Harness")
    
    total_latency = 0
    total_confidence = 0
    passed_compliance_count = 0
    
    print("🚀 Starting Batch Evaluation Harness...\n")
    
    with mlflow.start_run(run_name="Weekly_Benchmark"):
        for index, query in enumerate(test_suite):
            start_time = time.time()
            
            # Execute the graph using a unique thread ID for each evaluation run
            config = {"configurable": {"thread_id": f"eval_{index}_{time.time()}"}}
            
            # Run up to the breakpoint
            for output in app.stream({"query": query}, config=config):
                pass 
                
            # Resume past the breakpoint to finish execution
            for output in app.stream(None, config=config):
                pass
                
            latency = time.time() - start_time
            state = app.get_state(config).values
            
            # Extract metrics
            score = state.get("confidence_score", 0.0)
            verdict = state.get("compliance_verdict", "FAIL")
            
            total_latency += latency
            total_confidence += score
            if "PASS" in str(verdict).upper():
                passed_compliance_count += 1
                
            print(f"Query: '{query}'")
            print(f"  -> Latency: {latency:.2f}s | Score: {score}")
            print(f"  -> Verdict: {verdict}\n")

        # Calculate and log aggregate metrics
        avg_latency = total_latency / len(test_suite)
        avg_confidence = total_confidence / len(test_suite)
        pass_rate = (passed_compliance_count / len(test_suite)) * 100
        
        mlflow.log_metric("avg_latency_seconds", avg_latency)
        mlflow.log_metric("avg_hallucination_confidence", avg_confidence)
        mlflow.log_metric("compliance_pass_rate_percentage", pass_rate)
        
        print(f"✅ Evaluation Complete! Logged to local MLflow SQLite DB.")
        print(f"Average Confidence: {avg_confidence:.2f} | Pass Rate: {pass_rate}%")

if __name__ == "__main__":
    run_evaluation()
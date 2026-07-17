import os
from crewai import Agent, Task, Crew, LLM

# 1. Trick LiteLLM by using the OpenAI-compatible endpoint
# This bypasses all the broken Groq-specific caching formatting
crewai_llm = LLM(
    model="openai/llama-3.3-70b-versatile",
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ.get("GROQ_API_KEY"),
    temperature=0.1
)

# 2. Assign the native LLM to the agent
compliance_agent = Agent(
    role="Senior Financial Compliance Analyst",
    goal="Verify financial analyses to ensure no PII is exposed and monetary values are accurate based on the context.",
    backstory="You are a strict compliance officer at a major fintech company. You verify AI outputs against raw transaction logs.",
    llm=crewai_llm,
    verbose=True
)

def run_compliance_check(draft_answer: str, context: str) -> str:
    validation_task = Task(
        description=f"Review the draft answer against the context. Flag any hallucinated amounts or exposed PII. \nContext: {context}\nDraft: {draft_answer}",
        expected_output="A strict PASS or FAIL, followed by a 1-sentence explanation.",
        agent=compliance_agent
    )
    
    crew = Crew(
        agents=[compliance_agent],
        tasks=[validation_task],
        verbose=False
    )
    
    return crew.kickoff()
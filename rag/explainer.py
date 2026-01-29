from langchain_ollama import OllamaLLM


SYSTEM_PROMPT = """
You are a fraud risk analyst at a fintech company.

Explain why the transaction was flagged as fraud.
Be concise, factual, and non-technical.
Do NOT invent reasons.
Use only the evidence provided.
"""

def explain_fraud(vector_store):
    llm = OllamaLLM(
    model="mistral",
    temperature=0.2,
    num_ctx=2048,
    num_predict=256,
    num_gpu=0   # 🔴 FORCE CPU — THIS FIXES THE CUDA CRASH
)

    docs = vector_store.similarity_search(
        "Why was this transaction flagged as fraud?",
        k=5
    )

    context = "\n".join([doc.page_content for doc in docs])

    prompt = f"""
{SYSTEM_PROMPT}

Evidence:
{context}

Explanation:
"""

    return llm.invoke(prompt)


from langchain_ollama import OllamaLLM


def explain_fraud(vector_store, fraud_score, threshold, reason_tags, top_features, consistency_flag):
    # -------- LLM INIT (CPU SAFE) --------
    llm = OllamaLLM(
        model="mistral",
        temperature=0.2,
        num_ctx=2048,
        num_predict=512,
        num_gpu=0   # ✅ Force CPU (prevents CUDA crash)
    )

    # -------- RETRIEVE CONTEXT --------
    docs = vector_store.similarity_search(
        "fraud transaction explanation reasoning",
        k=3
    )

    context = "\n".join([doc.page_content for doc in docs])

    # -------- STRUCTURED PROMPT --------
    prompt = f"""
You are a senior fraud analyst at a fintech company.

Analyze the transaction using:
- Fraud Score: {fraud_score}
- Threshold: {threshold}
- Reason Tags: {reason_tags}
- Top Features: {top_features}
- Consistency Check: {consistency_flag}

Context:
{context}

Instructions:
1. Clearly state whether the transaction is fraudulent or legitimate.
2. Explain WHY using reason tags first (behavioral patterns).
3. Support it using model features (technical signals).
4. If there is a mismatch, explicitly highlight it.
5. Give a strong, confident conclusion. Avoid generic phrases.

Output format:

Decision:
...

Key Reasons:
...

Technical Insight:
...

Final Verdict:
...
"""

    # -------- DEBUG (Optional but useful) --------
    print("\n========= DEBUG PROMPT =========\n")
    print(prompt)
    print("\n================================\n")

    # -------- LLM CALL --------
    response = llm.invoke(prompt)

    return response


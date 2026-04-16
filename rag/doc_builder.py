from langchain_core.documents import Document

def build_documents(evidence_input):
    docs = []

    # 🔥 Handle both OLD (list) and NEW (dict) formats safely
    if isinstance(evidence_input, dict):
        evidence_list = evidence_input.get("evidence_text", [])
        reason_tags = evidence_input.get("reason_tags", [])
        top_features = evidence_input.get("top_contributors", [])
    else:
        evidence_list = evidence_input
        reason_tags = []
        top_features = []

    # 🧾 Convert evidence text into documents
    for ev in evidence_list:
        docs.append(
            Document(
                page_content=ev,
                metadata={"source": "fraud_engine"}
            )
        )

    # 🔥 Add reason tags as a document
    if reason_tags:
        docs.append(
            Document(
                page_content="Fraud signals: " + ", ".join(reason_tags),
                metadata={"source": "reason_tags"}
            )
        )

    # 🔥 Add top contributing features as a document
    if top_features:
        formatted_features = [
            f"{f}={val:.4f} (weight={imp:.4f})"
            for f, val, imp in top_features
        ]

        docs.append(
            Document(
                page_content="Top contributing features: " + ", ".join(formatted_features),
                metadata={"source": "model_insight"}
            )
        )

    return docs
from langchain_core.documents import Document

def build_documents(evidence_list):
    docs = []
    for ev in evidence_list:
        docs.append(
            Document(
                page_content=ev,
                metadata={"source": "fraud_engine"}
            )
        )
    return docs

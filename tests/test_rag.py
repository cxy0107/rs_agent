from src.rag import build_knowledge_base, create_qa_chain


def main():
    print("building knowledge base...")
    vectorstore = build_knowledge_base("knowledge_base")
    qa_chain = create_qa_chain(vectorstore)

    test_questions = [
        "NDVI 的计算公式是什么？",
        "NDWI 有哪两种常见类型？",
        "Sentinel-2 和 Landsat 8 的主要区别是什么？",
    ]

    for i, question in enumerate(test_questions, 1):
        print(f"\n=== 问题 {i}: {question} ===")
        result = qa_chain.invoke({"query": question})
        print(f"回答: {result['result']}")
        print(f"来源: {[doc.metadata['source'] for doc in result['source_documents']]}")


if __name__ == "__main__":
    main()

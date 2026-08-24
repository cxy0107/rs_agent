from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains import RetrievalQA
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from src.config import OPENAI_API_KEY, OPENAI_BASE_URL, MODEL_NAME

embeddings = HuggingFaceEmbeddings(
    model_name="paraphrase-multilingual-MiniLM-L12-v2"  # 支持中文，模型约 470MB
)

llm = ChatOpenAI(
    model=MODEL_NAME,
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_BASE_URL,
    temperature=0.1,
)

def build_knowledge_base(docs_dir="knowledge_base"):
    loader = DirectoryLoader(docs_dir, glob="**/*.txt", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"} )
    documents = loader.load()
    print(f"加载了 {len(documents)} 份文档")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300, chunk_overlap=0,
        separators=["\n\n", "\n", "\u3002", ".", " "]
    )
    chunks = text_splitter.split_documents(documents)
    print(f"切分为 {len(chunks)} 个文本块")

    vectorstore = Chroma.from_documents(
        documents=chunks, embedding=embeddings,
        persist_directory="chroma_db"
    )
    print("知识库构建完成！")
    return vectorstore

def create_qa_chain(vectorstore):
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm, chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 5}),
        return_source_documents=True,
    )
    return qa_chain

import os
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.retrievers import EnsembleRetriever
from langchain.retrievers.document_compressors import EmbeddingsFilter
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

class RAGPipeline:
    def __init__(self, folder_path: str):
        self.folder_path = folder_path
        self.embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
        self.llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", temperature=0)
        self.vectorstore = None
        self.retriever = None
        self._prepare()

    def _prepare(self):
        # 1. Load all PDFs in the folder
        all_docs = []
        for file in os.listdir(self.folder_path):
            if file.endswith(".pdf"):
                full_path = os.path.join(self.folder_path, file)
                loader = PyMuPDFLoader(full_path)
                docs = loader.load()
                all_docs.extend(docs)

        # 2. Split into chunks
        splitter = RecursiveCharacterTextSplitter(chunk_size=3074, chunk_overlap=300)
        chunks = splitter.split_documents(all_docs)
        print("chunks >>>", chunks)

        # 3. Store in vector DB
        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        
        print("stored in vectore store")

        # 4. Setup hybrid retriever
        retriever_1 = self.vectorstore.as_retriever(search_type="similarity", k=30)
        retriever_2 = MultiQueryRetriever.from_llm(retriever=self.vectorstore.as_retriever(), llm=self.llm)

        # Combine and rerank top 15
        ensemble = EnsembleRetriever(retrievers=[retriever_1, retriever_2], weights=[0.6, 0.4])
        reranker = EmbeddingsFilter(embeddings=self.embeddings, similarity_threshold=0.5, k=15)

        self.retriever = ensemble
        self.reranker = reranker

    def answer_query(self, query: str) -> str:
        retrieved_docs = self.retriever.invoke(query)
        filtered_docs = self.reranker.compress_documents(retrieved_docs, query=query)

        context = "\n".join([doc.page_content for doc in filtered_docs])
        prompt = f"Answer the question based on the context below:\n\n{context}\n\nQuestion: {query}"
        response = self.llm.invoke(prompt)
        return response.content


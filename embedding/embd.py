#OpenAIEmbeddings 

from langchain.embedding import OpenAIEmbeddings

embeddings = OpenAIEmbeddings()

vector = embedding.embed_query("LangChain is a framework for building LLM apps")

print(vector[:5])




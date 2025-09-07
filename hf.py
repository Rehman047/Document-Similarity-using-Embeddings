from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity

embedding=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

documents=["Pakistan is located in south aisa", "I hate frogs", "I love history"]

query="History Pakistan about south asia frogs love h"

doc_vec=embedding.embed_documents(documents)
query_vec=embedding.embed_query(query)

results=cosine_similarity(doc_vec,[query_vec]).reshape(3)

results=enumerate(results)

results=sorted(results,key=lambda x:x[1])

print(f"Results:\nQuery = {query}\nIS MOST SIMILAR TO\nDocument = {documents[results[-1][0]]}")
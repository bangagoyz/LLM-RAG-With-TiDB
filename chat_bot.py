import mysql.connector
import json
import ollama

from sentence_transformers import SentenceTransformer

OLLAMA_HOST = "http://localhost:11434"
OLLAMA_MODEL = "deepseek-llm:latest"

llm_agent = ollama.Client(host=OLLAMA_HOST)
embedder = SentenceTransformer('BAAI/bge-m3')

db = mysql.connector.connect(
  host = "<TIDB_host>",
  port = 4000,
  user = "<TIDB_user>",
  password = "<TIDB_password>",
  database = "RAG",
  ssl_ca = "<ssl_ca_path>",
  ssl_verify_cert = True,
  ssl_verify_identity = True
)


def search_document(database, query, k_top=5):
    results = []
    query_embedding_list = embedder.encode(query).tolist()
    query_embedding_str = json.dumps(query_embedding_list)

    curr = database.cursor()

    sql_query = f"""
        SELECT text, vec_cosine_distance(embedding, %s) AS distance
        FROM documents
        ORDER BY distance ASC
        LIMIT {k_top}
        """
    curr.execute(sql_query,(query_embedding_str,))
    search_results = curr.fetchall()
    database.commit()
    curr.close()
    
    for result in search_results:
        text, distance = result
        results.append({
            "text": text,
            "distance": distance
        })
    return results

def response_query(database, query):
    retrieved_docs = search_document(database, query)
    
    context ="\n".join([doc['text'] for doc in retrieved_docs])
    prompt = f"""
        Answer the following question based on the following context {context}
        and there is rule, 
        1. just answer the with the context,  
        2. if the answer is not in the context, say 'Maaf, saya tidak mengetahui jawaban dari pertanyaan tersebut'
        3. answer in indonesian language.
        4. dont make up answers if the answer is not in the context.
        \n question:{query}
"""

    response = llm_agent.chat(model=OLLAMA_MODEL, messages=[
        {
        'role':'user',
        'content': prompt
        }
    ])

    return response['message']['content']



if __name__ == "__main__":
    print("Chat Bot Starting......")
    while True:
        query_text = input("prompt: ")

        if query_text.lower() in ['exit', 'quit', 'q']:
            print("Exiting Chat Bot. Dadah")
            break
        
        response = response_query(database=db, query=query_text)
        print("Chatbot : ", response)

print("Chatbot Selesai")
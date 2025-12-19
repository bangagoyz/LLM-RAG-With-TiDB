import json
import pandas as pd
import mysql.connector

from sentence_transformers import SentenceTransformer


#membuat instance untuk embedder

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

curr = db.cursor()

# read data knowledge
df = pd.read_csv('data_knowledge.csv')
for index, row in df.iterrows():
    text = str(row['question']) + " " + str(row['answer'])
    
    try:
        embedding_list = embedder.encode(text).tolist()
        embedding_str = json.dumps(embedding_list)

        sql_querry = """
            INSERT INTO documents (text, embedding) VALUES (%s, %s)  
        """

        curr.execute(sql_querry, (text, embedding_str))
        print(f"data index-{index} berhasil ditambahkan")

    except Exception as e:
        print(f"data index-{index} error: {e}")
        print(f"data index-{index} Gagal ditambahkan")

db.commit()
curr.close()
print("data berhasil ditambahkan")
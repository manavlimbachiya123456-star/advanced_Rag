import os
from dotenv import load_dotenv

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model=os.environ["CHAT_MODEL"],
    temperature=0
)

embeddings = GoogleGenerativeAIEmbeddings(
    model=os.environ["EMBEDDING_MODEL"]
)
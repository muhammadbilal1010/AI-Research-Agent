import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
	raise RuntimeError(
		"GOOGLE_API_KEY is not set. Add it to a .env file or set it in PowerShell."
	)

llm = ChatGoogleGenerativeAI(model="gemini-3.6-flash", temperature=0.7)

response = llm.invoke("Hello, how are you?")
print(response.content)


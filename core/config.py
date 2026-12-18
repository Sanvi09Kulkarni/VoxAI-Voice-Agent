import os
from dotenv import load_dotenv

load_dotenv()  # .env hai to load karega, nahi hai (jaise cloud pe) to chup rahega

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

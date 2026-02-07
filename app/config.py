from dotenv import load_dotenv
import os

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
ELASTICSEARCH_NODE = os.getenv("ELASTICSEARCH_NODE")

if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY environment variable is not set")

if not ELASTICSEARCH_NODE:
    raise ValueError("ELASTICSEARCH_NODE environment variable is not set")

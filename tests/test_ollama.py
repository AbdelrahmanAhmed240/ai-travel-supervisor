from config import get_model

llm = get_model()

response = llm.invoke("Say hello in one sentence.")

print(response.content)
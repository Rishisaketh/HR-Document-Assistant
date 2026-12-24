
from rag_engine import generate_rag_answer

questions = [
    "What is Arun Kumar's designation?",
    "How many years of experience does Arun Kumar have?",
    "What programming experience does Arun Kumar have?"
]

for question in questions:
    answer = generate_rag_answer(question)
    print("\nQuestion:", question)
    print("Answer:", answer)

print("\nUser Question:", question)
print("\nAI Answer:", answer)

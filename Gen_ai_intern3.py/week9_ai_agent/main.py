
from agent import run_agent

while True:

    question = input("\nYou: ")

    if question.lower() == "exit":
        print("Goodbye!")
        break

    answer = run_agent(question)

    print("\nAssistant:", answer)

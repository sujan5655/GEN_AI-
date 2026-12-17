
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)
from langchain_core.messages import HumanMessage, AIMessage
load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    max_tokens=500,
    api_key=os.getenv("GROQ_API_KEY")
)

# Define the chatbot prompt

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        # "You are a friendly AI assistant. "
        # "Explain technical concepts in simple language "
        # "and provide practical examples."
        "Imagine you are an AI assistant.."
    ),

    MessagesPlaceholder(variable_name="chat_history"),

    ("human", "{question}")
])

# Connect prompt and model
chain = prompt | llm

chat_history = []

while True:

    question = input("\nYou: ")

    if question.lower() == "exit":
        print("Goodbye!")
        break

    response = chain.invoke({
        "question": question,
        "chat_history": chat_history
    })

    print("\nAssistant:", response.content)

    # Save user message
    chat_history.append(
        HumanMessage(content=question)
    )

    # Save assistant response
    chat_history.append(
        AIMessage(content=response.content)
    )

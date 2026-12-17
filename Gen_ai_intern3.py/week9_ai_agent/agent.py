
import os
import json

from groq import Groq
from dotenv import load_dotenv

from tools import calculator, search_web, tools

load_dotenv()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

available_tools = {
    "calculator": calculator,
    "search_web": search_web
}


def execute_tool(tool_call):

    function_name = tool_call.function.name

    arguments = json.loads(
        tool_call.function.arguments
    )

    function = available_tools.get(function_name)

    if function is None:
        raise ValueError(f"Unknown tool: {function_name}")

    result = function(**arguments)

    return str(result)


def run_agent(user_question):

    messages = [
        {
            "role": "user",
            "content": user_question
        }
    ]

    while True:

        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )

        assistant_message = response.choices[0].message

        # If there are no tool calls, return the final answer
        if not assistant_message.tool_calls:

            return assistant_message.content

        # Add assistant tool-call message to conversation
        messages.append(
            assistant_message.model_dump(exclude_none=True)
        )

        # Execute requested tools
        for tool_call in assistant_message.tool_calls:

            result = execute_tool(tool_call)

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result
            })

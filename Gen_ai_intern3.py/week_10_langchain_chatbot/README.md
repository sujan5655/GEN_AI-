pip install langchain langchain-groq python-dotenv

1. ChatGroq

This is LangChain's integration for communicating with Groq models.

2. temperature=0.7

Controls the randomness of generated responses. Higher values generally produce more varied outputs.

3. max_tokens=500

Sets the maximum number of output tokens for the response.

4. llm.invoke()

Sends a message to the model and returns its response.

5. response.content

Extracts the actual text from the returned AI message.

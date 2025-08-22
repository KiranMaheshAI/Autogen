import asyncio
import os

from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_core.tools import FunctionTool
from autogen_agentchat.messages import TextMessage
from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.ui import Console
from dotenv import load_dotenv

# Load Environment Variables
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY environment variable is not set.")

# Initialize OpenAI model client
openai_client = OpenAIChatCompletionClient(model="gpt-4o-mini", api_key=api_key)

# Define a custom function to reverse a string
def reverse_string(text: str) -> str:
    """Function to reverse a string."""
    return text[::-1]

# Register the function as a tool
reverse_tool = FunctionTool( 
    reverse_string,
    description="Tool to reverses the input string.",
) 

# Create an assistant agent with the OpenAI client and the reverse tool
agent = AssistantAgent(
    name="ReverseStringAgent",
    model_client=openai_client,
    tools=[reverse_tool],
    system_message="You are a helpful assistant that reverses strings.",
)

async def main():

    # Send a message to the agent
    response = await agent.run(task="Hello, World!")

    # Print the response from the agent
    print(f"Agent Response: {response.messages[-1].content}")

if __name__ == "__main__":
    asyncio.run(main())
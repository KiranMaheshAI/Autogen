import asyncio
import os

from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_core.tools import FunctionTool
from autogen_agentchat.messages import TextMessage
from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from dotenv import load_dotenv

# Load Environment Variables
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY environment variable is not set.")

# Initialize OpenAI model client
openai_client = OpenAIChatCompletionClient(model="gpt-4o-mini", api_key=api_key)

# Create an assistant agent with the OpenAI client and the reverse tool
agent = AssistantAgent(
    name="Assistant",
    model_client=openai_client,
    description="You are a helpful assistant that can write poetry.",
    system_message="You are a helpful assistant",
)

# Create an assistant agent with the OpenAI client and the reverse tool
user_agent = UserProxyAgent(
    name="UserProxy",
    description="A proxy agent that represents the user.",
    input_func=input
)

termination = TextMentionTermination("APPROVE")

# Create a team with the assistant agent and user proxy agent
team = RoundRobinGroupChat(
    participants=[agent, user_agent],
    termination_condition=termination,
)

stream = team.run_stream(task = "Write a poem about the sea")

async def main():

    # Send a message to the agent
    response = await Console(stream)

    # Print the response from the agent
    print(f"Agent Response: {response.messages[-1].content}")

if __name__ == "__main__":
    asyncio.run(main())
# Providing feedback during a Run

import asyncio
import os
from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.messages import TextMessage
from autogen_ext.models.openai import OpenAIChatCompletionClient
from dotenv import load_dotenv
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.ui import Console

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
model_client = OpenAIChatCompletionClient(model='gpt-4o', api_key=api_key)

assistant = AssistantAgent(
    name="Assistant",
    model_client=model_client,
    system_message="You are a helpful assistant that can assist with tasks.",
)
user_proxy = UserProxyAgent(
    name="UserProxy",
    description="A proxy agent that represents the user.",
    input_func=input
)

termination_condition = TextMentionTermination("APPROVE")

team = RoundRobinGroupChat(
    participants=[assistant, user_proxy],
    termination_condition=termination_condition,
    max_turns=10
)

stream = team.run_stream(task="Write a poem about INDIA")
async def main():
    await Console(stream)

if __name__ == "__main__":
    asyncio.run(main())
    # print("Task completed.")
import asyncio
import os
from dotenv import load_dotenv
from autogen_agentchat.agents import AssistantAgent, CodeExecutorAgent
from autogen_agentchat.messages import TextMessage, TaskResult
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.code_executors.docker import DockerCommandLineCodeExecutor
from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_core import CancellationToken

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY environment variable is not set.")

async def main():
    # Initialize OpenAI model client
    openai_client = OpenAIChatCompletionClient(model="gpt-4o", api_key=api_key)

    docker = DockerCommandLineCodeExecutor(
        work_dir='code',
        timeout=120,  # Timeout in seconds
    )

    code_executor_agent = CodeExecutorAgent(
        name="CodeExecutorAgent",
        code_executor=docker,
    )

    problem_solver_agent = AssistantAgent(
        name="DsaProblemSolverAgent",
        model_client=openai_client,
        description="An agent that can solve DSA problems.",
        system_message="""
            You are a problem solver agent that is an expert in solving DSA problems.
            you will be working with code executor agent to execute the code.
            You will be given a task and you should.
            At the beginning of your response you have to specify your plan to solve the task.
            Then you should give the code in a code block.(Python).
            You should write the code in a one code block at a time and then pass it to code executor to execute it. 
            Make sure that we have atleast 3 test cases for the code you write.
            Once the code is executed and if the same has been successfully, you have the results.
            You should explain the code execution result.
            In the end once the code is executed successfully, you have to say "STOP" to stop the converstion.
        """
    )

    termination = TextMentionTermination("STOP")
    team = RoundRobinGroupChat(
        participants=[problem_solver_agent, code_executor_agent],
        termination_condition=termination,
        max_turns=10,
    )

    try:
        await docker.start()
        task = "Write a python code to add two numbers."
        async for message in team.run_stream(task=task):
            if isinstance(message, TextMessage):
                print("==="* 20)
                print(f"{message.source}: {message}")
            elif isinstance(message, TaskResult):
                print('Stop Reason: ', message.stop_reason)
    except Exception as e:
        print(f"Error: {e}")
    finally:
        await docker.stop()


if __name__ == "__main__":
    asyncio.run(main())
import asyncio
from autogen_agentchat.agents import CodeExecutorAgent
from autogen_agentchat.messages import TextMessage
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.code_executors.docker import DockerCommandLineCodeExecutor
from autogen_core import CancellationToken

async def main():
    docker = DockerCommandLineCodeExecutor(
        work_dir='coding',
        timeout=120,  # Timeout in seconds
    )

    code_executor_agent = CodeExecutorAgent(
        name="CodeExecutorAgent",
        code_executor=docker,
    )

    task = TextMessage(
        content='''Here is some code
```python
print('Hello World')
```
        ''',
    source = "user")
    await docker.start()
    try:
        result = await code_executor_agent.on_messages(
            messages=[task],
            cancellation_token=CancellationToken(),
        )
        print(f"Code Execution Result: {result.chat_message}")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        await docker.stop()


if __name__ == "__main__":
    asyncio.run(main())
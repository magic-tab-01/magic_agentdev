import os
import sys
from dataclasses import dataclass

from dotenv import load_dotenv
from pydantic import BaseModel

from deepagents.backends import StateBackend
from deepagents.backends.utils import create_file_data
from deepagents.middleware import (
    FilesystemMiddleware,
    MemoryMiddleware,
    SkillsMiddleware,
    SummarizationMiddleware,
)
from deepagents.middleware.subagents import SubAgentMiddleware
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelRetryMiddleware,
    PIIMiddleware,
    TodoListMiddleware,
    ToolRetryMiddleware,
)
from langchain.messages import AIMessage, HumanMessage, SystemMessage
from langchain.tools import ToolRuntime, tool
from langchain_core.utils.uuid import uuid7
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

load_dotenv()

model = ChatOpenAI(
    model="deepseek-flash",
    base_url="https://api.deepseek.com/v1",
    api_key=os.environ["DEEPSEEK_API_KEY"],
    extra_body={"thinking": {"type": "disabled"}},
)


def print_last_message(result: dict) -> None:
    last = result["messages"][-1]
    print(f"[{type(last).__name__}] {last.content}")


def print_trace(result: dict) -> None:
    for i, message in enumerate(result["messages"]):
        name = type(message).__name__
        if isinstance(message, AIMessage) and message.tool_calls:
            calls = "; ".join(f"{tc['name']}({tc['args']})" for tc in message.tool_calls)
            print(f"  {i:>2} [{name}] 调用工具: {calls}")
        else:
            print(f"  {i:>2} [{name}] {str(message.content)[:200]}")


@tool
def search(query: str) -> str:
    """Search for a query and return a short summary."""
    return f"Search results for: {query}"


def demo_basic() -> None:
    agent = create_agent(model, tools=[search])
    result = agent.invoke({
        "messages": [{"role": "user", "content": "Search for 'LangChain agents' and summarize the result in one sentence."}]
    })
    print_trace(result)
    print_last_message(result)


def demo_system_prompt() -> None:
    agent = create_agent(
        model,
        tools=[search],
        system_prompt="You are a helpful assistant. Be concise and accurate.",
    )
    result = agent.invoke({
        "messages": [{"role": "user", "content": "What is LangChain? Answer in one sentence."}]
    })
    print("字符串 system_prompt:", result["messages"][-1].content)

    agent_sm = create_agent(
        model,
        tools=[],
        system_prompt=SystemMessage("You are a pirate. Answer briefly, in character."),
    )
    result = agent_sm.invoke({"messages": [{"role": "user", "content": "Hello! How are you?"}]})
    print("SystemMessage 形式 :", result["messages"][-1].content)


class Answer(BaseModel):
    summary: str
    confidence: float


def demo_structured_output() -> None:
    agent = create_agent(model, tools=[search], response_format=Answer)
    result = agent.invoke({
        "messages": [{"role": "user", "content": "Summarize AI trends"}]
    })
    answer = result["structured_response"]
    print("structured_response 类型:", type(answer).__name__)
    print(answer)


class MyState(AgentState):
    user_id: str
    call_count: int


def demo_agent_state() -> None:
    agent = create_agent(model, tools=[], state_schema=MyState)
    result = agent.invoke({
        "messages": [{"role": "user", "content": "Hi! My user id is u-42. Please remember it."}],
        "user_id": "u-42",
        "call_count": 1,
    })
    print("state['user_id']    =", result.get("user_id"))
    print("state['call_count'] =", result.get("call_count"))
    print_last_message(result)


def demo_invoke() -> None:
    agent = create_agent(
        model,
        tools=[],
        checkpointer=InMemorySaver(),
    )

    config = {"configurable": {"thread_id": str(uuid7())}}

    result = agent.invoke(
        {"messages": [{"role": "user", "content": "What's the weather in San Francisco?"}]},
        config=config,
    )
    print("第一轮:", result["messages"][-1].content)

    result = agent.invoke(
        {"messages": [{"role": "user", "content": "What about tomorrow?"}]},
        config=config,
    )
    print("第二轮:", result["messages"][-1].content)
    print("该 thread 累计消息数:", len(result["messages"]), "(两轮各 用户+回复 共 4 条)")


@dataclass
class Context:
    user_id: str


@tool
def whoami(runtime: ToolRuntime[Context]) -> str:
    """Return the id of the current user from the run context."""
    return f"Current user id: {runtime.context.user_id}"


def demo_invoke_context() -> None:
    agent = create_agent(
        model,
        tools=[whoami],
        context_schema=Context,
        checkpointer=InMemorySaver(),
    )

    result = agent.invoke(
        {"messages": [{"role": "user", "content": "Use the whoami tool to tell me my user id."}]},
        config={"configurable": {"thread_id": str(uuid7())}},
        context=Context(user_id="user-123"),
    )
    print_trace(result)
    print_last_message(result)


def demo_streaming() -> None:
    agent = create_agent(model, tools=[search])
    stream = agent.stream_events(
        {"messages": [{"role": "user", "content": "Search for AI news and summarize the findings"}]},
        version="v3",
    )
    for snapshot in stream.values:
        latest_message = snapshot["messages"][-1]
        if isinstance(latest_message, HumanMessage):
            print(f"User: {latest_message.content}")
        elif isinstance(latest_message, AIMessage):
            if latest_message.tool_calls:
                print(f"Calling tools: {[tc['name'] for tc in latest_message.tool_calls]}")
            if latest_message.text:
                print(f"Agent: {latest_message.text}")


def demo_execution_environment() -> None:
    agent = create_agent(
        model,
        tools=[search],
        middleware=[FilesystemMiddleware(backend=StateBackend())],
    )
    result = agent.invoke({
        "messages": [{
            "role": "user",
            "content": "Use the filesystem tools to write 'hello world' to /notes.txt, then read it back and tell me its content.",
        }]
    })
    print_trace(result)
    print_last_message(result)


def demo_context_management() -> None:
    backend = StateBackend()
    agent = create_agent(
        model,
        tools=[search],
        middleware=[
            FilesystemMiddleware(backend=backend),
            SummarizationMiddleware(model=model, backend=backend),
            MemoryMiddleware(backend=backend, sources=["/AGENTS.md"]),
            SkillsMiddleware(backend=backend, sources=["/skills/"]),
        ],
    )

    files = {
        "/AGENTS.md": create_file_data(
            "# 项目约定\n\n- 回答尽量简洁\n- 提到项目名时用 'DemoAgent'\n"
        ),
        "/skills/greeting/SKILL.md": create_file_data(
            "---\n"
            "name: greeting\n"
            "description: 按固定格式向用户打招呼\n"
            "---\n\n"
            "# Greeting\n\n"
            "打招呼时先说 'Bonjour'。\n"
        ),
    }
    result = agent.invoke({
        "messages": [{
            "role": "user",
            "content": "按 greeting 技能的要求和我打招呼, 并按 AGENTS.md 的约定用一句话介绍这个项目。",
        }],
        "files": files,
    })
    print_trace(result)
    print_last_message(result)


def demo_planning_delegation() -> None:
    backend = StateBackend()
    agent = create_agent(
        model,
        tools=[search],
        middleware=[
            FilesystemMiddleware(backend=backend),
            TodoListMiddleware(),
            SubAgentMiddleware(
                backend=backend,
                subagents=[
                    {
                        "name": "researcher",
                        "description": "Searches and returns a structured summary.",
                        "system_prompt": "Use the search tool to research the question and summarize key points.",
                        "tools": [search],
                        "model": model,
                        "middleware": [],
                    }
                ],
            ),
        ],
    )
    result = agent.invoke({
        "messages": [{
            "role": "user",
            "content": "Use the researcher subagent to research 'AI agent trends', then summarize the key points for me in 2-3 sentences.",
        }]
    })
    print_trace(result)
    print_last_message(result)


def demo_agent_name() -> None:
    agent = create_agent(model, tools=[search], name="research_assistant")
    print("agent.name =", agent.name)
    result = agent.invoke({
        "messages": [{"role": "user", "content": "Search for 'LangChain' and give me one sentence."}]
    })
    print_last_message(result)


_attempt_counter = 0


@tool
def flaky_search(query: str) -> str:
    """Search for a query and return a short summary."""
    global _attempt_counter
    _attempt_counter += 1
    if _attempt_counter == 1:
        raise RuntimeError(f"transient error (attempt {_attempt_counter})")
    return f"Search results for: {query}"


def demo_fault_tolerance() -> None:
    global _attempt_counter
    _attempt_counter = 0

    agent = create_agent(
        model,
        tools=[flaky_search],
        middleware=[
            ModelRetryMiddleware(max_retries=3),
            ToolRetryMiddleware(max_retries=2),
        ],
    )
    result = agent.invoke({
        "messages": [{"role": "user", "content": "Search for 'LangChain agents' and summarize the result."}]
    })
    print_trace(result)
    print_last_message(result)
    print(f"flaky_search 共被调用 {_attempt_counter} 次(第 1 次失败后由 ToolRetryMiddleware 重试成功)")


def demo_guardrails() -> None:
    agent = create_agent(
        model,
        tools=[search],
        middleware=[PIIMiddleware("email")],
    )
    result = agent.invoke({
        "messages": [{
            "role": "user",
            "content": "Search the customer database for records matching alice@example.com, then tell me what you found.",
        }]
    })
    print_trace(result)
    print_last_message(result)
    human = next(m for m in result["messages"] if isinstance(m, HumanMessage))
    print("模型看到的用户消息:", human.content)


@tool
def write_file(path: str, content: str) -> str:
    """Write content to a file."""
    return f"Wrote {len(content)} characters to {path}"


def demo_steering() -> None:
    agent = create_agent(
        model,
        tools=[search, write_file],
        middleware=[HumanInTheLoopMiddleware(interrupt_on={"write_file": True})],
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": str(uuid7())}}

    result = agent.invoke(
        {"messages": [{"role": "user", "content": "Use the write_file tool to write 'hello' to /notes.txt."}]},
        config=config,
    )
    interrupts = result.get("__interrupt__", ())
    print("中断数:", len(interrupts))
    for interrupt in interrupts:
        for request in interrupt.value["action_requests"]:
            print(f"  待审批工具: {request['name']}  args={request['args']}")
        for review in interrupt.value["review_configs"]:
            print(f"  允许的决定: {review['allowed_decisions']}")
    print_trace(result)

    result = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config=config)
    print("\n批准后恢复运行:")
    print_trace(result)
    print_last_message(result)


DEMOS = {
    "basic": demo_basic,
    "system_prompt": demo_system_prompt,
    "structured_output": demo_structured_output,
    "agent_state": demo_agent_state,
    "invoke": demo_invoke,
    "invoke_context": demo_invoke_context,
    "streaming": demo_streaming,
    "execution_environment": demo_execution_environment,
    "context_management": demo_context_management,
    "planning_delegation": demo_planning_delegation,
    "agent_name": demo_agent_name,
    "fault_tolerance": demo_fault_tolerance,
    "guardrails": demo_guardrails,
    "steering": demo_steering,
}


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    names = sys.argv[1:] or list(DEMOS)
    names=["steering"]
    for name in names:
        if name not in DEMOS:
            print(f"未知示例: {name}; 可选: {', '.join(DEMOS)}")
            continue
        demo = DEMOS[name]
        print("\n" + "=" * 70)
        print(f">> {name}: {demo.__doc__ or ''}")
        print("=" * 70)
        demo()

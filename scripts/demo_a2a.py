"""Demo: expose the text2sql workflow over the Agent2Agent (A2A) protocol and call it.

The production workflow does NOT use A2A; this script only shows what it would look like.
a2a-sdk is not a project dependency, so pull it in for this run only:

    uv run --with 'a2a-sdk>=0.3.4,<0.4.0' python scripts/demo_a2a.py            # offline, fake models
    uv run --with 'a2a-sdk>=0.3.4,<0.4.0' python scripts/demo_a2a.py --live     # real Qwen endpoint

What it does, in one process:
  [server] google.adk.a2a.utils.agent_to_a2a.to_a2a() wraps the agent as a Starlette app;
           uvicorn serves it on http://localhost:PORT.
  [1] GET the Agent Card (/.well-known/agent-card.json): the agent's name, skills, RPC URL.
  [2] POST a raw JSON-RPC "message/send": what goes over the wire, no ADK on the client side.
  [3] RemoteA2aAgent: an ADK agent in *another* runner that forwards to the A2A server,
      i.e. how a second agent system would use text2sql as a sub-agent.
"""

import argparse
import asyncio
import json
import socket
import sys
import uuid
import warnings
from pathlib import Path

import httpx
import uvicorn
from google.adk.a2a.utils.agent_to_a2a import to_a2a
from google.adk.agents import BaseAgent
from google.adk.agents.remote_a2a_agent import RemoteA2aAgent
from google.adk.events import Event
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from text2sql.agents.planned_agent.qwen_workflow import root_agent

warnings.filterwarnings("ignore", message=r"\[EXPERIMENTAL\]")
warnings.filterwarnings("ignore", category=FutureWarning)

QUESTION = "各區域的總營收是多少？"
CARD_PATH = "/.well-known/agent-card.json"


class CycleModel(BaseLlm):
    """Offline stand-in for Qwen: returns its replies in turn, forever."""
    replies: list[str]
    calls: int = 0

    async def generate_content_async(self, llm_request, stream=False):
        text = self.replies[self.calls % len(self.replies)]
        self.calls += 1
        yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text=text)]))


def fake_workflow():
    agent = root_agent.clone()
    sql = 'SELECT Region, SUM("Total Revenue") AS Revenue FROM sales_data GROUP BY Region ORDER BY Revenue DESC'
    agent.sub_agents[0].model = CycleModel(model="fake_sql", replies=[json.dumps({"sql": sql})])
    agent.sub_agents[1].model = CycleModel(model="fake_review",
                                           replies=[json.dumps({"accepted": True, "reason": "ok"})])
    agent.sub_agents[2].model = CycleModel(model="fake_report", replies=[json.dumps(
        {"answer": "四個區域的總營收如表，依營收由高到低排列。",
         "chart_type": "bar", "x_column": "Region", "y_column": "Revenue"}, ensure_ascii=False)])
    agent.sub_agents[3].model = CycleModel(model="fake_intent", replies=[json.dumps(
        {"intent": "sales_query", "reason": "查詢銷售資料"}, ensure_ascii=False)])
    return agent


class Text2SQLA2AFacade(BaseAgent):
    """The workflow keeps its answer in state.final_answer, not in event text.
    A2A clients only see message/artifact parts, so this facade runs the workflow and
    then emits one extra message with the public answer.

    The workflow's events must still be yielded: the Runner applies each event's
    state_delta to the session, and the next stage reads that state."""

    async def _run_async_impl(self, ctx):
        async for event in self.sub_agents[0].run_async(ctx):
            yield event
        state = ctx.session.state
        parts = [types.Part(text=state.get("final_answer") or "（沒有答案）")]
        if state.get("chart_json"):
            trace = json.loads(state["chart_json"])["data"][0]
            parts.append(types.Part(text=f"[chart] plotly {trace['type']}, x = {list(trace['x'])}"))
        yield Event(invocation_id=ctx.invocation_id, author=self.name,
                    content=types.Content(role="model", parts=parts))


def banner(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


async def main(live: bool, port: int | None):
    port = port or free_port()
    workflow = root_agent.clone() if live else fake_workflow()
    facade = Text2SQLA2AFacade(
        name="text2sql", sub_agents=[workflow],
        description="回答 sales_data（全球銷售資料）的中文問題：寫 SQL、在唯讀 SQLite 執行、回傳答案與圖表。",
    )
    app = to_a2a(facade, host="localhost", port=port)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    serve = asyncio.create_task(server.serve())
    while not server.started:
        if serve.done():
            raise SystemExit(f"A2A server failed to start on port {port}")
        await asyncio.sleep(0.05)
    base = f"http://localhost:{port}"
    print(f"[server] A2A server up at {base}  (models: {'live Qwen' if live else 'fake, offline'})")

    try:
        async with httpx.AsyncClient(timeout=600) as http:
            banner(f"[1] GET {CARD_PATH}  — Agent Card")
            card = (await http.get(base + CARD_PATH)).json()
            print(json.dumps(card, ensure_ascii=False, indent=2))

            banner("[2] POST JSON-RPC message/send  — raw protocol")
            request = {
                "jsonrpc": "2.0", "id": 1, "method": "message/send",
                "params": {"message": {
                    "role": "user", "messageId": uuid.uuid4().hex,
                    "parts": [{"kind": "text", "text": QUESTION}],
                }},
            }
            print(">>> request\n" + json.dumps(request, ensure_ascii=False, indent=2))
            reply = (await http.post(card["url"], json=request)).json()
            result = reply.get("result", reply)
            print("<<< response (abridged)")
            print(f"  kind      = {result.get('kind')}")
            print(f"  taskId    = {result.get('id')}")
            print(f"  status    = {result.get('status', {}).get('state')}")
            print(f"  history   = {len(result.get('history', []))} messages (user + intermediate agent output)")
            for artifact in result.get("artifacts", []):
                for part in artifact.get("parts", []):
                    if part.get("kind") == "text":
                        print(f"  artifact  : {part['text']}")
            if "error" in reply:
                print(json.dumps(reply["error"], ensure_ascii=False, indent=2))

        banner("[3] RemoteA2aAgent  — another ADK app using text2sql as a remote agent")
        remote = RemoteA2aAgent(name="remote_text2sql", agent_card=base + CARD_PATH,
                                description="遠端 text2sql agent（經由 A2A）")
        runner = InMemoryRunner(agent=remote, app_name="a2a_client_demo")
        session = await runner.session_service.create_session(app_name="a2a_client_demo", user_id="demo")
        message = types.Content(role="user", parts=[types.Part(text=QUESTION)])
        async for event in runner.run_async(user_id="demo", session_id=session.id, new_message=message):
            for part in (event.content.parts if event.content else []):
                if part.text:
                    print(f"  event from {event.author}: {part.text}")
    finally:
        server.should_exit = True
        await serve


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live", action="store_true", help="use the real Qwen endpoint instead of fake models")
    parser.add_argument("--port", type=int, default=None, help="default: any free port")
    args = parser.parse_args()
    asyncio.run(main(args.live, args.port))

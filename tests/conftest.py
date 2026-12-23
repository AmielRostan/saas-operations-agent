import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from saas_ops.db import seed_db


@pytest.fixture
def db_path(monkeypatch, tmp_path):
    path = tmp_path / "test.sqlite3"
    monkeypatch.setenv("SAAS_DB_PATH", str(path))
    return seed_db(path)


class ScriptedModel(GenericFakeChatModel):
    """Offline chat model: replays plans and tool calls through the real agent graph."""

    plans: list = []
    planner_prompts: list = []

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        def next_plan(prompt):
            self.planner_prompts.append(prompt)
            plan = self.plans.pop(0)
            if isinstance(plan, Exception):
                raise plan
            return plan

        return RunnableLambda(next_plan)


@pytest.fixture
def scripted():
    """Build a model from replies: text, or a list of (tool, args) calls."""

    def build(*replies, plans=()):
        messages = []
        for turn, reply in enumerate(replies):
            if isinstance(reply, str):
                messages.append(AIMessage(reply))
                continue
            calls = [
                {"name": name, "args": args, "id": f"call-{turn}-{index}"}
                for index, (name, args) in enumerate(reply)
            ]
            messages.append(AIMessage("", tool_calls=calls))
        return ScriptedModel(
            messages=iter(messages), plans=list(plans), planner_prompts=[]
        )

    return build

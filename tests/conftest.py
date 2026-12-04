import pytest

from sqlagent.db import connect
from sqlagent.sample_db import build


@pytest.fixture(scope="session")
def db_path(tmp_path_factory):
    return build(tmp_path_factory.mktemp("db") / "shop.db")


@pytest.fixture
def conn(db_path):
    connection = connect(db_path)
    yield connection
    connection.close()


class FakeLLM:
    """Replies with scripted answers, in order, and records what it was sent."""

    name = "fake"

    def __init__(self, *replies: str):
        self.replies = list(replies)
        self.calls: list[list[dict]] = []

    def chat(self, messages):
        self.calls.append([dict(m) for m in messages])
        return self.replies.pop(0)


@pytest.fixture
def fake_llm():
    return FakeLLM

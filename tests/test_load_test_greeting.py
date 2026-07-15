from unittest.mock import Mock

from agent import start_load_test_greeting_if_enabled


def test_load_test_greeting_is_disabled_by_default(monkeypatch) -> None:
    monkeypatch.delenv("LOAD_TEST_GREETING", raising=False)
    session = Mock()

    started = start_load_test_greeting_if_enabled(session)

    assert started is False
    session.generate_reply.assert_not_called()


def test_load_test_greeting_starts_when_enabled(monkeypatch) -> None:
    monkeypatch.setenv("LOAD_TEST_GREETING", "1")
    session = Mock()

    started = start_load_test_greeting_if_enabled(session)

    assert started is True
    session.generate_reply.assert_called_once_with(
        instructions="请只说一句: 你好, 我们开始并发测试。"
    )

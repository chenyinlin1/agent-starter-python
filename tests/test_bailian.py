from livekit.agents import stt

from bailian import BailianSTT, BailianTTS
from bailian.stt import asr_message_to_events, build_realtime_url


def test_build_realtime_url_replaces_existing_model() -> None:
    url = build_realtime_url(
        "wss://dashscope.aliyuncs.com/api-ws/v1/realtime?model=old",
        "qwen3-asr-flash-realtime",
    )

    assert url == (
        "wss://dashscope.aliyuncs.com/api-ws/v1/realtime"
        "?model=qwen3-asr-flash-realtime"
    )


def test_asr_interim_event_combines_confirmed_and_stash_text() -> None:
    events = asr_message_to_events(
        {
            "type": "conversation.item.input_audio_transcription.text",
            "event_id": "event-1",
            "language": "zh",
            "text": "今天天气",
            "stash": "怎么样",
        },
        default_language="zh",
    )

    assert len(events) == 1
    assert events[0].type == stt.SpeechEventType.INTERIM_TRANSCRIPT
    assert events[0].alternatives[0].text == "今天天气怎么样"
    assert events[0].alternatives[0].language == "zh"


def test_asr_final_event_uses_completed_transcript() -> None:
    events = asr_message_to_events(
        {
            "type": "conversation.item.input_audio_transcription.completed",
            "event_id": "event-2",
            "language": "zh",
            "transcript": "今天天气怎么样?",
        },
        default_language="zh",
    )

    assert len(events) == 1
    assert events[0].type == stt.SpeechEventType.FINAL_TRANSCRIPT
    assert events[0].alternatives[0].text == "今天天气怎么样?"


def test_bailian_components_report_provider_and_models() -> None:
    asr = BailianSTT(
        api_key="test-key",
        model="qwen3-asr-flash-realtime",
        base_url="wss://dashscope.aliyuncs.com/api-ws/v1/realtime",
    )
    tts = BailianTTS(
        api_key="test-key",
        model="cosyvoice-v3-flash",
        voice="longanyang",
        base_url="wss://dashscope.aliyuncs.com/api-ws/v1/inference",
    )

    assert asr.provider == "Alibaba Cloud Model Studio"
    assert asr.model == "qwen3-asr-flash-realtime"
    assert tts.provider == "Alibaba Cloud Model Studio"
    assert tts.model == "cosyvoice-v3-flash"
    assert tts.sample_rate == 24000

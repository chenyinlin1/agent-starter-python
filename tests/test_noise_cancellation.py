from unittest.mock import Mock

from livekit.plugins import ai_coustics

from agent import create_noise_cancellation


def test_noise_cancellation_is_disabled_without_api_key(monkeypatch) -> None:
    monkeypatch.delenv("AI_COUSTICS_API_KEY", raising=False)

    assert create_noise_cancellation() is None


def test_noise_cancellation_uses_direct_ai_coustics_auth(monkeypatch) -> None:
    monkeypatch.setenv("AI_COUSTICS_API_KEY", "test-license-key")
    enhancer = object()
    audio_enhancement = Mock(return_value=enhancer)
    monkeypatch.setattr(ai_coustics, "audio_enhancement", audio_enhancement)

    assert create_noise_cancellation() is enhancer

    audio_enhancement.assert_called_once()
    kwargs = audio_enhancement.call_args.kwargs
    assert kwargs["model"] == ai_coustics.EnhancerModel.QUAIL_VF_S
    assert kwargs["auth"].provider == "aiCousticsApi"
    assert kwargs["auth"].license_key == "test-license-key"

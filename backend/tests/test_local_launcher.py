from pathlib import Path


def test_local_launcher_explicitly_defaults_to_hybrid_without_hotwords() -> None:
    launcher = Path(__file__).parents[2] / "scripts" / "run-local.sh"
    contents = launcher.read_text()

    assert 'export VAD_PROVIDER="${VAD_PROVIDER:-hybrid}"' in contents
    assert "Streaming boundaries: WebRTC" in contents
    assert "Segment validation: Silero" in contents
    assert "STT_HOTWORDS" in contents
    assert "export STT_HOTWORDS=" not in contents


def test_local_launcher_supports_opt_in_russian_cuda_profile() -> None:
    contents = (Path(__file__).parents[2] / "scripts" / "run-local.sh").read_text()

    assert 'export STT_PROFILE="${STT_PROFILE:-cuda}"' in contents
    assert contents.count('"${STT_PROFILE}" == "cuda_ru"') == 4
    assert 'stt_model="${STT_MODEL:-large-v3-turbo}"' in contents
    assert 'stt_language="${STT_LANGUAGE-ru}"' in contents
    assert 'echo "  STT hotwords: ${STT_HOTWORDS:-none}"' in contents


def test_local_launcher_explicitly_defaults_to_cached_e5_without_reembedding() -> None:
    contents = (Path(__file__).parents[2] / "scripts" / "run-local.sh").read_text()
    assert (
        'export EMBEDDING_MODEL_ID="${EMBEDDING_MODEL_ID:-intfloat/multilingual-e5-small}"'
        in contents
    )
    assert "${HOME}/.meeting-copilot/models/multilingual-e5-small" in contents
    assert "meeting-copilot-kb-reembed" not in contents

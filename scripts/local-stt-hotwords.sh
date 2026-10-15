#!/usr/bin/env bash
# Sourced by run-local.sh after exported values and .env.local are resolved.

if [[ -v STT_HOTWORDS ]]; then
  if [[ -n "${STT_HOTWORDS}" ]]; then
    stt_hotwords_source="explicit"
  else
    stt_hotwords_source="none (explicit empty)"
  fi
elif [[ "${STT_PROFILE}" == "cuda" || "${STT_PROFILE}" == "cuda_ru" ]]; then
  stt_core_hotwords="$(uv run python -c 'from meeting_copilot_backend.stt_terminology import core_hotwords; print(core_hotwords())')"
  if [[ -z "${stt_core_hotwords}" ]]; then
    echo "The measured CORE STT glossary resolved to an empty value." >&2
    return 1
  fi
  export STT_HOTWORDS="${stt_core_hotwords}"
  stt_hotwords_source="local-HQ default core glossary"
else
  stt_hotwords_source="none"
fi

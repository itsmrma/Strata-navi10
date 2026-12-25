# Qwen Code Configuration for Local Mistral 5 Nano (Privacy-First)

This guide configures **Qwen Code** to talk exclusively to your local or LAN Strata server serving **Mistral 5 Nano** (`262144` context, `Q8_0` KV) with telemetry, cloud fallback, and usage reporting disabled.

> **Privacy note:** Replace `<LAN_HOST>` with your server's local IP or hostname (or use `127.0.0.1` on the same machine) and export `STRATA_API_KEY` in your shell instead of committing secrets to files.

## 1. Environment variables (recommended)

Add to your local shell profile (for example `~/.bashrc` or `~/.zshrc`, never committed to git):

```bash
# Point Qwen Code to your local/LAN Strata OpenAI-compatible endpoint
export OPENAI_BASE_URL="http://127.0.0.1:8080/v1"   # or http://<LAN_HOST>:8080/v1
export OPENAI_API_KEY="${STRATA_API_KEY:-strata-local}"
export OPENAI_MODEL="mistral-5-nano"

# Disable telemetry, crash reporting, and automatic update checks
export QWEN_TELEMETRY_ENABLED="false"
export DO_NOT_TRACK="1"
export NO_UPDATE_NOTIFIER="1"
```

## 2. `~/.qwen/settings.json`

Create or update `~/.qwen/settings.json` with a local-only OpenAI-compatible provider:

```json
{
  "security": {
    "auth": {
      "selectedType": "openai"
    }
  },
  "model": {
    "name": "mistral-5-nano",
    "contextWindow": 262144,
    "maxOutputTokens": 64000
  },
  "modelProviders": {
    "openai": [
      {
        "id": "mistral-5-nano",
        "name": "Mistral 5 Nano (Local Strata)",
        "envKey": "OPENAI_API_KEY",
        "baseUrl": "http://127.0.0.1:8080/v1",
        "generationConfig": {
          "contextWindowSize": 262144,
          "maxOutputTokens": 64000,
          "temperature": 0.2,
          "timeout": 900000
        }
      }
    ]
  },
  "telemetry": {
    "enabled": false,
    "logPrompts": false
  },
  "privacy": {
    "usageStatisticsEnabled": false
  },
  "general": {
    "enableAutoUpdate": false,
    "disableAutoUpdate": true
  }
}
```

> If connecting from another machine on your LAN, change `baseUrl` to `"http://<LAN_HOST>:8080/v1"` and set `OPENAI_API_KEY` to match the `STRATA_API_KEY` used when starting `start-lan.sh`.

## 3. Recommended settings for 256K context & tool calling

- **Timeout (`900000` ms / 15 min):** Long prompts (128K–256K tokens) on a 6 GB RX 5600 XT take noticeable prefill time before the first token arrives; a generous client read timeout prevents premature disconnects.
- **Native tool calls & reasoning:** Strata's `nemochonk_dialect` parses Mistral 5 Nano's Tekken v15 `[THINK]...[/THINK]` and `[TOOL_CALLS]...[ARGS]...` blocks into standard OpenAI `reasoning_content` and `tool_calls` fields automatically.
- **Zero cloud leakage:** Do not configure fallback OAuth/DashScope/OpenAI cloud credentials in `~/.qwen/settings.json` or the environment. Verify requests stay local by checking the Strata server monitor log (`--api-monitor`).

## 4. Quick verification

```bash
# 1. Verify the server advertises mistral-5-nano
curl -sS -H "Authorization: Bearer ${OPENAI_API_KEY}" \
  "${OPENAI_BASE_URL}/models"

# 2. Launch Qwen Code
qwen
```

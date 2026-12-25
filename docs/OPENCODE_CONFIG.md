# OpenCode Configuration for Local Mistral 5 Nano (Privacy-First)

This guide configures **OpenCode** to use your local or LAN Strata server serving **Mistral 5 Nano** (`262144` context, `Q8_0` KV) with telemetry, sharing, auto-updates, and external cloud providers disabled.

> **Privacy note:** Never hardcode personal LAN IPs, hostnames, or API keys in tracked repositories. Keep secrets in environment variables (`STRATA_API_KEY`) and use `127.0.0.1` or `<LAN_HOST>` placeholders in shared configs.

## 1. Environment variables (local shell)

Add to your local shell profile (for example `~/.bashrc` or `~/.zshrc`):

```bash
export STRATA_API_KEY="strata-local"   # match the key passed to start-lan.sh
export OPENCODE_DISABLE_AUTOUPDATE="true"
export OPENCODE_DISABLE_LSP_DOWNLOAD="false"
export DO_NOT_TRACK="1"
```

## 2. `~/.config/opencode/opencode.json` (or project `opencode.json`)

Use `@ai-sdk/openai-compatible` pointing directly at your Strata server:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "autoupdate": false,
  "share": "disabled",
  "disabled_providers": [
    "openai",
    "anthropic",
    "google",
    "openrouter",
    "xai",
    "groq",
    "deepseek",
    "mistral",
    "opencode"
  ],
  "provider": {
    "strata-local": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Strata Local",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "{env:STRATA_API_KEY}",
        "timeout": 900000
      },
      "models": {
        "mistral-5-nano": {
          "name": "Mistral 5 Nano (256K Q8)",
          "tool_call": true,
          "reasoning": true,
          "temperature": true,
          "limit": {
            "context": 262144,
            "output": 64000
          }
        }
      }
    }
  },
  "model": "strata-local/mistral-5-nano",
  "small_model": "strata-local/mistral-5-nano"
}
```

> **LAN setup:** If OpenCode runs on a laptop/workstation and Strata runs on your headless Linux server, replace `http://127.0.0.1:8080/v1` with `http://<LAN_HOST>:8080/v1` and ensure `STRATA_API_KEY` matches on both hosts.

## 3. Why these privacy & reliability flags matter

- `"share": "disabled"`: prevents OpenCode from uploading conversation transcripts to external share URLs.
- `"autoupdate": false` + `OPENCODE_DISABLE_AUTOUPDATE=true`: prevents background update network calls.
- `"disabled_providers"`: removes cloud providers from the model picker so prompts cannot accidentally route outside your local network.
- `"apiKey": "{env:STRATA_API_KEY}"`: reads the bearer token from the environment without storing secrets in `opencode.json`.
- `"timeout": 900000`: allows up to 15 minutes for 128K–256K prefill on a 6 GB RX 5600 XT before first token.
- `"tool_call": true` & `"reasoning": true`: enables native tool-calling and reasoning display backed by Strata's Tekken v15 dialect parser.

## 4. Quick verification

```bash
# Check server reachability and model id
curl -sS -H "Authorization: Bearer ${STRATA_API_KEY}" \
  "http://127.0.0.1:8080/v1/models"

# Start OpenCode
opencode
```

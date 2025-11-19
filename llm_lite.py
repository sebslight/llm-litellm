import os
import httpx
import llm
from llm.default_plugins.openai_models import Chat
from pydantic import Field
from typing import Optional
from enum import Enum
import json
import click
import base64

# --- FIX START: Mandatory Monkey Patch ---
# The llm library crashes if we add 'None' to attachment_types, but it also
# rejects files if resolve_type() returns None.
# We MUST patch resolve_type to force a valid string for .m4a files.

_original_resolve_type = llm.Attachment.resolve_type


def _patched_resolve_type(self):
    # 1. Try standard resolution first
    ctype = _original_resolve_type(self)
    if ctype:
        return ctype

    # 2. Manual Fallbacks for types system mimetypes often miss
    path_str = str(self.path).lower()
    if path_str.endswith(".m4a"):
        return "audio/mp4"

    return None


llm.Attachment.resolve_type = _patched_resolve_type
# --- FIX END ---

# Try to import AsyncChat, but make it optional for older LLM versions
try:
    from llm.default_plugins.openai_models import AsyncChat

    HAS_ASYNC_CHAT = True
except ImportError:
    AsyncChat = None
    HAS_ASYNC_CHAT = False


class ReasoningEffortEnum(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class _mixin:
    class Options(Chat.Options):
        reasoning_effort: Optional[str] = Field(
            description='One of "high", "medium", or "low" to control reasoning effort (mapped to thinking budget)',
            default=None,
        )

    def build_kwargs(self, prompt, stream):
        kwargs = super().build_kwargs(prompt, stream)

        if prompt.options.reasoning_effort:
            kwargs["reasoning_effort"] = prompt.options.reasoning_effort

        if prompt.attachments:
            special_attachments = []
            for a in prompt.attachments:
                # Use the patched resolution
                ctype = a.resolve_type()

                if not ctype:
                    continue

                # Logic: If it's NOT a standard image, handle it via LiteLLM 'file'
                if (
                    ctype not in {"image/png", "image/jpeg", "image/webp", "image/gif"}
                    or ctype.startswith("audio/")
                    or ctype.startswith("video/")
                    or ctype == "application/pdf"
                ):
                    special_attachments.append((a, ctype))

            if special_attachments:
                messages = kwargs.get("messages", [])
                if messages and messages[-1].get("role") == "user":
                    last_msg = messages[-1]
                    content = last_msg.get("content")

                    if isinstance(content, str):
                        content = [{"type": "text", "text": content}]
                        last_msg["content"] = content

                    for attachment, mime_type in special_attachments:
                        try:
                            data_bytes = attachment.content_bytes()
                            b64_data = base64.b64encode(data_bytes).decode("utf-8")

                            data_uri = f"data:{mime_type};base64,{b64_data}"

                            file_payload = {
                                "type": "file",
                                "file": {"file_data": data_uri},
                            }
                            content.append(file_payload)
                        except Exception as e:
                            print(f"Error encoding attachment {attachment.path}: {e}")

        return kwargs


class LiteLLMChat(_mixin, Chat):
    needs_key = "litellm"
    key_env_var = "LITELLM_KEY"

    def __init__(self, model_id, model_name, api_base, **kwargs):
        self._model_name = model_name
        super().__init__(model_id, api_base=api_base, **kwargs)

        # Standard strict types (We removed 'None' to fix the crash)
        self.attachment_types = {
            "image/png",
            "image/jpeg",
            "image/webp",
            "image/gif",
            "audio/wav",
            "audio/mp3",
            "audio/mpeg",
            "audio/ogg",
            "audio/flac",
            "audio/mp4",
            "audio/x-m4a",
            "application/pdf",
            "video/mp4",
        }
        self._model_name = model_name

    @property
    def model_name(self):
        return self._model_name

    @model_name.setter
    def model_name(self, value):
        self._model_name = value

    def __str__(self):
        return self.model_id


if HAS_ASYNC_CHAT:

    class LiteLLMAsyncChat(_mixin, AsyncChat):
        needs_key = "litellm"
        key_env_var = "LITELLM_KEY"

        def __init__(self, model_id, model_name, api_base, **kwargs):
            self._model_name = model_name
            super().__init__(model_id, api_base=api_base, **kwargs)
            self._model_name = model_name

        @property
        def model_name(self):
            return self._model_name

        @model_name.setter
        def model_name(self, value):
            self._model_name = value

        def __str__(self):
            return self.model_id
else:
    LiteLLMAsyncChat = None


def get_litellm_url():
    litellm_url = os.getenv("LITELLM_URL")
    if not litellm_url:
        raise ValueError(
            "LITELLM_URL environment variable is required. "
            "Please set it to your LiteLLM server URL (e.g., http://localhost:4000)"
        )

    if not litellm_url.endswith("/v1"):
        if litellm_url.endswith("/"):
            litellm_url = litellm_url + "v1"
        else:
            litellm_url = litellm_url + "/v1"

    return litellm_url


def get_litellm_models():
    try:
        litellm_url = get_litellm_url()
        key = llm.get_key("", "litellm", "LITELLM_KEY")
        headers = {}
        if key:
            headers["Authorization"] = f"Bearer {key}"

        response = httpx.get(f"{litellm_url}/models", headers=headers, timeout=10.0)
        response.raise_for_status()

        models_data = response.json()
        if "data" in models_data:
            return models_data["data"]
        else:
            return models_data
    except Exception as e:
        print(f"Warning: Could not fetch models from LiteLLM server: {e}")
        return [
            {"id": "gpt-3.5-turbo", "object": "model"},
            {"id": "gpt-4", "object": "model"},
        ]


@llm.hookimpl
def register_models(register):
    try:
        litellm_url = get_litellm_url()
    except ValueError:
        return

    models = get_litellm_models()

    for model in models:
        model_id = model.get("id", "unknown")
        model_name = model_id

        kwargs = dict(
            model_id=f"litellm/{model_id}",
            model_name=model_name,
            api_base=litellm_url,
        )

        chat_model = LiteLLMChat(**kwargs)

        if HAS_ASYNC_CHAT:
            async_chat_model = LiteLLMAsyncChat(**kwargs)
            register(chat_model, async_chat_model)
        else:
            register(chat_model)


@llm.hookimpl
def register_commands(cli):
    @cli.group()
    def litellm():
        "Commands relating to the llm-lite plugin"

    @litellm.command()
    @click.option("json_", "--json", is_flag=True, help="Output as JSON")
    def models(json_):
        "List available LiteLLM models"
        try:
            all_models = get_litellm_models()
            if json_:
                click.echo(json.dumps(all_models, indent=2))
            else:
                for model in all_models:
                    model_id = model.get("id", "unknown")
                    click.echo(f"- id: {model_id}")
        except Exception as e:
            click.echo(f"Error fetching models: {e}", err=True)

    @litellm.command()
    def status():
        "Check LiteLLM server status"
        try:
            litellm_url = get_litellm_url()
            key = llm.get_key("", "litellm", "LITELLM_KEY")
            headers = {}
            if key:
                headers["Authorization"] = f"Bearer {key}"

            health_url = litellm_url.replace("/v1", "/health")
            response = httpx.get(health_url, headers=headers, timeout=5.0)

            if response.status_code == 200:
                click.echo(f"✅ LiteLLM server is running at {litellm_url}")
            else:
                click.echo(
                    f"⚠️  LiteLLM server responded with status {response.status_code}"
                )
        except Exception as e:
            click.echo(f"❌ Cannot connect to LiteLLM server: {e}", err=True)

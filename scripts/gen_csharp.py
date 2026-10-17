"""Generate the Unity client's C# message classes from server/protocol/messages.py.

    uv run python -m scripts.gen_csharp          # write client-unity/.../Protocol/Messages.g.cs
    uv run python -m scripts.gen_csharp --check  # exit 1 if the file is stale (tests/test_protocol.py runs this)

Each pydantic model becomes a C# class with Newtonsoft.Json field names. Literal fields become strings, with a
static class of their allowed values (e.g. IntentAction.WalkTo), so the client never hardcodes a wire string.
"""

import sys
import types
import typing
from pathlib import Path

from pydantic import BaseModel

from server.config import REPO_ROOT
from server.protocol import messages

OUTPUT = REPO_ROOT / "client-unity" / "Assets" / "Silverhand" / "Scripts" / "Protocol" / "Messages.g.cs"
MODELS: tuple[type[BaseModel], ...] = (
    messages.Vec3, messages.Quat, messages.Seat, messages.Anchor, messages.Target,
    *messages.CLIENT_MESSAGES, *messages.SERVER_MESSAGES,
)


def pascal(name: str) -> str:
    return "".join(part[:1].upper() + part[1:] for part in name.split("_"))


def _unwrap_optional(annotation) -> tuple[object, bool]:
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return args[0], True
    return annotation, False


def cs_type(annotation) -> str:
    inner, optional = _unwrap_optional(annotation)
    origin = typing.get_origin(inner)
    if origin is typing.Literal or inner is str:
        return "string"
    if origin is list:
        return f"List<{cs_type(typing.get_args(inner)[0])}>"
    if isinstance(inner, type) and issubclass(inner, BaseModel):
        return inner.__name__
    value_type = {float: "float", int: "int", bool: "bool"}.get(inner)
    if value_type is None:
        raise TypeError(f"no C# mapping for {annotation!r}")
    return f"{value_type}?" if optional else value_type


def cs_default(annotation, default) -> str | None:
    if default is None or (isinstance(default, list) and not default):
        inner, _ = _unwrap_optional(annotation)
        return f"new {cs_type(annotation)}()" if typing.get_origin(inner) is list else None
    if isinstance(default, bool):
        return "true" if default else "false"
    if isinstance(default, str):
        return f'"{default}"'
    if isinstance(default, float):
        return f"{default!r}f"
    if isinstance(default, int):
        return str(default)
    raise TypeError(f"no C# default for {default!r}")


def literal_values(annotation) -> tuple[str, ...]:
    inner, _ = _unwrap_optional(annotation)
    return typing.get_args(inner) if typing.get_origin(inner) is typing.Literal else ()


def model_class(model: type[BaseModel]) -> str:
    lines = []
    if model.__doc__:
        lines.append(f"    /// <summary>{' '.join(model.__doc__.split())}</summary>")
    lines += ["    [Serializable]", f"    public class {model.__name__}", "    {"]
    for name, field in model.model_fields.items():
        if field.description:
            lines.append(f"        /// <summary>{field.description}</summary>")
        default = None if field.is_required() else cs_default(field.annotation, field.default)
        init = f" = {default}" if default is not None else ""
        lines.append(f'        [JsonProperty("{name}")] public {cs_type(field.annotation)} {pascal(name)}{init};')
    lines.append("    }")
    return "\n".join(lines)


def value_classes(model: type[BaseModel]) -> list[str]:
    out = []
    for name, field in model.model_fields.items():
        values = literal_values(field.annotation)
        if name == "type" or not values:
            continue
        consts = "\n".join(f'        public const string {pascal(v)} = "{v}";' for v in values)
        out.append(f"    public static class {model.__name__}{pascal(name)}\n    {{\n{consts}\n    }}")
    return out


def parse_method() -> str:
    cases = "\n".join(
        f'                case "{m.model_fields["type"].default}": return obj.ToObject<{m.__name__}>();'
        for m in messages.SERVER_MESSAGES
    )
    return f"""    public static class Messages
    {{
        public const int ProtocolVersion = {messages.PROTOCOL_VERSION};

        static readonly JsonSerializerSettings Settings = new JsonSerializerSettings
        {{
            NullValueHandling = NullValueHandling.Ignore,
        }};

        /// <summary>Serialize a client message for the data channel.</summary>
        public static string Serialize(object message) => JsonConvert.SerializeObject(message, Settings);

        /// <summary>A server message, or null if its type is unknown (e.g. a newer server).</summary>
        public static object ParseServer(string json)
        {{
            var obj = JObject.Parse(json);
            switch ((string)obj["type"])
            {{
{cases}
                default: return null;
            }}
        }}
    }}"""


def generate() -> str:
    blocks = [model_class(m) for m in MODELS]
    blocks += [v for m in MODELS for v in value_classes(m)]
    blocks.append(parse_method())
    body = "\n\n".join(blocks)
    return f"""// <auto-generated>
// Generated by scripts/gen_csharp.py from server/protocol/messages.py. Do not edit; rerun the script.
// Spec: protocol/README.md
// </auto-generated>
using System;
using System.Collections.Generic;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace Silverhand.Protocol
{{
{body}
}}
"""


def main() -> None:
    code = generate()
    if "--check" in sys.argv:
        if not OUTPUT.exists() or OUTPUT.read_text() != code:
            sys.exit(f"{OUTPUT.relative_to(REPO_ROOT)} is stale: run `uv run python -m scripts.gen_csharp`")
        return
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(code)
    print(f"wrote {Path(OUTPUT).relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()

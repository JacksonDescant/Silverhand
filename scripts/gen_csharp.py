"""Generate the Unity client's C# protocol code: message classes from server/protocol/messages.py, and her motion
table from protocol/motions.yaml.

    uv run python -m scripts.gen_csharp          # write client-unity/.../Protocol/Messages.g.cs and Motions.g.cs
    uv run python -m scripts.gen_csharp --check  # exit 1 if either is stale (tests/test_protocol.py runs this)

Each pydantic model becomes a C# class with Newtonsoft.Json field names. Literal fields become strings, with a
static class of their allowed values (e.g. IntentAction.WalkTo), so the client never hardcodes a wire string.
The motion table is a static dictionary (Motions.All) of the fields the headset plays motions with, as MotionSpec
(not Motion, which is UnityEngine's base class of clips).
"""

import sys
import types
import typing
from pathlib import Path

from pydantic import BaseModel

from server.body import motions
from server.config import REPO_ROOT
from server.protocol import messages

OUTPUT = REPO_ROOT / "client-unity" / "Assets" / "Silverhand" / "Scripts" / "Protocol" / "Messages.g.cs"
MOTIONS_OUTPUT = OUTPUT.with_name("Motions.g.cs")
SERVER_ONLY = {"prompt", "aliases", "cooldown"}  # motion fields the headset doesn't need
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


def cs_literal(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return f'"{value}"'
    return f"{float(value)!r}f"


def generate_motions() -> str:
    fields = {name: f for name, f in motions.Motion.model_fields.items() if name not in SERVER_ONLY}
    members = "\n".join(f"        public {cs_type(f.annotation)} {pascal(name)};" for name, f in fields.items())
    entries = []
    for motion in motions.load_motions().values():
        values = ", ".join(f"{pascal(name)} = {cs_literal(value)}" for name in fields
                           if (value := getattr(motion, name)) not in (None, "", 0, False))
        entries.append(f'            ["{motion.name}"] = new MotionSpec {{ {values} }},')
    consts = "\n\n".join(value_classes(motions.Motion))
    return f"""// <auto-generated>
// Generated by scripts/gen_csharp.py from protocol/motions.yaml. Do not edit; rerun the script.
// Spec: protocol/motions.yaml and protocol/README.md ("Motions")
// </auto-generated>
using System.Collections.Generic;

namespace Silverhand.Protocol
{{
    /// <summary>{' '.join(motions.Motion.__doc__.split())}</summary>
    public sealed class MotionSpec
    {{
{members}
    }}

    public static class Motions
    {{
        /// <summary>Every motion by name, in protocol/motions.yaml's order.</summary>
        public static readonly IReadOnlyDictionary<string, MotionSpec> All = new Dictionary<string, MotionSpec>
        {{
{chr(10).join(entries)}
        }};
    }}

{consts}
}}
"""


def main() -> None:
    outputs = {OUTPUT: generate(), MOTIONS_OUTPUT: generate_motions()}
    if "--check" in sys.argv:
        stale = [path for path, code in outputs.items() if not path.exists() or path.read_text() != code]
        if stale:
            sys.exit(f"{', '.join(str(p.relative_to(REPO_ROOT)) for p in stale)} stale: "
                     "run `uv run python -m scripts.gen_csharp`")
        return
    for path, code in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code)
        print(f"wrote {Path(path).relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()

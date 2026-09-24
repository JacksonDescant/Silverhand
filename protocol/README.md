# Protocol

This is the spec for everything that crosses a boundary:
- **LLM output markup**, parsed by `server/brain/tags.py`.
- **Data-channel messages**, defined as pydantic models on the server and matching C# classes on the client.

Update this file whenever a message changes.

## LLM output markup
To be defined in M1.

## Data channel (client ↔ server)
To be defined in M5, after the M4.5 transport spike.

"""03_streaming.py — Token-by-token SSE streaming.

Requires a function deployed with streaming enabled.
Each yielded chunk is a string token printed as it arrives.

Run:
    python 03_streaming.py
"""

from zylora import Zylora

zy = Zylora()

print("Streaming response: ", end="", flush=True)

for token in zy.stream("my-llm-fn", {"prompt": "Tell me a one-sentence GPU joke."}):
    print(token, end="", flush=True)

print()  # newline after stream ends

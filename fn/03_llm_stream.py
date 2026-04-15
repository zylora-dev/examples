"""fn/03_llm_stream.py — Token streaming from an LLM on an H100.

Shows:
- gpu="h100" for large model inference
- .stream() for SSE token-by-token output
- min_instances=0 (scale to zero when idle)

Deploy:
    zy deploy fn/03_llm_stream.py

Run:
    python fn/03_llm_stream.py
"""

import zylora


@zylora.fn(
    gpu="h100",
    packages=["vllm"],
    timeout=120,
    min_instances=0,        # scale to zero — cold starts ~30 s for vLLM
    max_instances=4,
    concurrency=8,          # vLLM handles concurrent requests internally
)
def generate(prompt: str, max_tokens: int = 256) -> str:
    """Generate text with Mistral-7B via vLLM."""
    from vllm import LLM, SamplingParams

    llm = LLM(model="mistralai/Mistral-7B-Instruct-v0.3")
    params = SamplingParams(max_tokens=max_tokens, temperature=0.7)
    outputs = llm.generate([prompt], params)
    return outputs[0].outputs[0].text


if __name__ == "__main__":
    prompt = "Explain backpropagation in one paragraph, for a 10-year-old."

    print(f"Prompt: {prompt}\n")
    print("Response (streaming): ", end="", flush=True)

    for token in generate.stream(prompt):
        print(token, end="", flush=True)

    print()  # newline after stream

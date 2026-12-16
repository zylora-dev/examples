# Zylora Examples

Working examples for the [Zylora](https://zylora.dev) serverless GPU platform.

## 1. Deploy a function

Each folder in `functions/` is a complete project: `zylora.toml` says how to run it, `main.py` holds the code, `requirements.txt` lists
the libraries.

| Folder | What it does |
|---|---|
| [functions/hello](./functions/hello) | The smallest possible function |
| [functions/embed](./functions/embed) | Text embeddings; deploys as `my-embed-fn`, used by the client examples |

```bash
zy login
cd functions/embed
zy deploy
zy invoke my-embed-fn --input '{"text": "hello"}'
```

For speech to text, a chat server (vLLM or llama.cpp) and more, use a template: `zy templates list`, or see
[zylora-dev/templates](https://github.com/zylora-dev/templates).

## 2. Call it from Python

```bash
pip install zylora
export ZYLORA_API_KEY=zy_live_...
python python/01_hello_gpu.py
```

See [python/README.md](./python/README.md) for every client example. The TypeScript SDK is
[`@zylora/sdk`](https://www.npmjs.com/package/@zylora/sdk).

Docs: [docs.zylora.dev](https://docs.zylora.dev)

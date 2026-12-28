# Ling Steering

Serve Ling 3.2 Air and Flash FP8 with SGLang on Linux and 80 GB H100s.

| Model | GPUs | Context | Active requests |
| --- | --- | ---: | ---: |
| Air | 4 · TP4 | 1,048,576 | 8 |
| Flash | 8 · TP8 / EP8 | 524,288 | 4 |

Use the matching Air/Flash image or an existing SGLang environment with Python 3.12, CUDA 13, Git, a C compiler and Python headers. Outside the image, set `SGLANG_PACKAGE_DIR` and `VLLM_PACKAGE_DIR` to the respective Python package directories. Preparation reads five attention helpers from vLLM 0.35.0 and verifies the patched sources. Flash also needs `markdown-it-py==4.3.0`.

Choose one model and a fresh runtime directory. Mount a trusted checkpoint read-only. The server loads its model code.

```bash
python3 prepare.py air /tmp/ling-air
MODEL_DIR=/models/Ling-3.2-air bash /tmp/ling-air/serve.sh
```

```bash
python3 prepare.py flash /tmp/ling-flash
MODEL_DIR=/models/Ling-3.2-flash bash /tmp/ling-flash/serve.sh
```

Flash reserves 512 GB of host RAM for HiCache. Set `PROFILE=text_906k` for text only without HiCache. Air also supports `STEERING_CONTEXT_LENGTH=524288`.

Wait for `GET /health` on `127.0.0.1:30000`. Override `HOST` and `PORT` as needed.

For Flash, use `recheck_control: 2` as the client default. Start each conversation with an empty `thinking_history`.

```bash
curl -fsS http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Ling-3.2-flash","messages":[{"role":"user","content":"What is 13 + 28?"}],"max_tokens":256,"vllm_xargs":{"recheck_control":2,"thinking_history":[]}}'
```

On later Flash turns, pass the last accepted response’s `sglext.thinking_history` as `vllm_xargs.thinking_history`. Include prior assistant `reasoning_content` for cross-turn matching.

For Air, use `Ling-3.2-air` and omit `vllm_xargs`. For untreated requests on either model, use `"vllm_xargs":{"recheck_control":0}`.

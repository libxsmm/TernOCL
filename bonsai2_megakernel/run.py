#!/usr/bin/env python3
"""Tokenize a chat prompt (OpenVINO GenAI GGUF tokenizer), run the megakernel engine and/or the
OpenVINO GenAI reference with greedy decoding, and compare the generated token ids.

  run.py ids   --prompt TEXT --out ids.txt
  run.py ref   --ids ids.txt --n N --out ref.txt      (OpenVINO GenAI LLMPipeline on GPU, greedy)
  run.py text  --ids gen.txt                           (detokenize)
  run.py cmp   a.txt b.txt
"""
import argparse
import os
import sys
import time

GGUF = os.environ.get("BONSAI_GGUF", "/data/nfs_home/egeorgan/bonsai2_b70/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf")


def tokenizer():
    import openvino_genai as og
    try:
        return og.Tokenizer(GGUF)
    except Exception as e:  # older GenAI: go through the pipeline
        print("Tokenizer(gguf) failed:", e, file=sys.stderr)
        return og.LLMPipeline(GGUF, "CPU", GGUF_READER="FRONTEND").get_tokenizer()


def read_ids(p):
    return [int(v) for v in open(p).read().split()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("files", nargs="*")
    ap.add_argument("--prompt", default="Explain photosynthesis in two sentences.")
    ap.add_argument("--ids")
    ap.add_argument("--file")
    ap.add_argument("--vary", action="store_true", help="ttft: change token 4 per run (defeats prefix caching)")
    ap.add_argument("--out")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--int8", action="store_true", help="OV: GPU_TERNOCL_INT2_INT8_PREFILL")
    a = ap.parse_args()
    if a.cmd == "ids":
        tok = tokenizer()
        text = tok.apply_chat_template([{"role": "user", "content": a.prompt}], add_generation_prompt=True)
        ids = tok.encode(text, add_special_tokens=False).input_ids.data[0].tolist()
        open(a.out, "w").write(" ".join(map(str, ids)) + "\n")
        print(f"{len(ids)} prompt tokens", file=sys.stderr)
        print(repr(text), file=sys.stderr)
    elif a.cmd == "longids":  # chat prompt of exactly --n tokens: instruction + the head of --file
        tok = tokenizer()
        marker = "@@DOC@@"
        text = tok.apply_chat_template([{"role": "user", "content": "Summarize the following document in three "
                                         "bullet points.\n\n" + marker}], add_generation_prompt=True)
        pre, post = text.split(marker)
        enc = lambda x: tok.encode(x, add_special_tokens=False).input_ids.data[0].tolist()
        head, tail, doc = enc(pre), enc(post), enc(open(a.file).read())
        k = a.n - len(head) - len(tail)
        assert 0 < k <= len(doc), (k, len(doc))
        ids = head + doc[:k] + tail
        open(a.out, "w").write(" ".join(map(str, ids)) + "\n")
        print(f"{len(ids)} prompt tokens", file=sys.stderr)
    elif a.cmd == "ref":
        import numpy as np
        import openvino as ov
        import openvino_genai as og
        ids = read_ids(a.ids)
        pipe = og.LLMPipeline(GGUF, "GPU", GGUF_READER="FRONTEND")
        cfg = og.GenerationConfig(max_new_tokens=a.n, do_sample=False, ignore_eos=True)
        inp = ov.Tensor(np.array([ids], dtype=np.int64))
        mask = ov.Tensor(np.ones((1, len(ids)), dtype=np.int64))
        ti = og.TokenizedInputs(inp, mask)
        pipe.generate(ti, cfg)
        t = time.time()
        r = pipe.generate(ti, cfg)
        dt = time.time() - t
        out = list(r.tokens[0])
        open(a.out, "w").write(" ".join(map(str, out)) + "\n")
        print(f"ref: {len(out)} tokens in {dt:.2f} s", file=sys.stderr)
        print(pipe.get_tokenizer().decode(out), file=sys.stderr)
    elif a.cmd == "text":
        tok = tokenizer()
        print(tok.decode(read_ids(a.ids)))
    elif a.cmd == "ttft":
        import numpy as np
        import openvino as ov
        import openvino_genai as og
        ids = read_ids(a.ids)
        if a.int8:  # internal release option: only settable through the environment
            import os
            os.environ["OV_GPU_TERNOCL_INT2_INT8_PREFILL"] = "1"
        pipe = og.LLMPipeline(GGUF, "GPU", GGUF_READER="FRONTEND")
        cfg = og.GenerationConfig(max_new_tokens=a.n, do_sample=False, ignore_eos=True)
        ti = og.TokenizedInputs(ov.Tensor(np.array([ids], dtype=np.int64)),
                                ov.Tensor(np.ones((1, len(ids)), dtype=np.int64)))
        for i in range(4):
            if a.vary:  # a different prompt per run (token 4 changed): no prefix / KV reuse across runs
                v = list(ids)
                v[4] = (v[4] + 1 + i) % 150000
                ti = og.TokenizedInputs(ov.Tensor(np.array([v], dtype=np.int64)),
                                        ov.Tensor(np.ones((1, len(v)), dtype=np.int64)))
            r = pipe.generate(ti, cfg)
            pm = r.perf_metrics
            print(f"OV{' int8' if a.int8 else ''} {len(ids)}-token prompt: TTFT {pm.get_ttft().mean:.1f} ms, "
                  f"TPOT {pm.get_tpot().mean:.2f} ms" + (" (warm-up)" if i == 0 else ""))
        if a.out:
            open(a.out, "w").write(" ".join(map(str, r.tokens[0])) + "\n")
    elif a.cmd == "cmp":
        x, y = read_ids(a.files[0]), read_ids(a.files[1])
        n = min(len(x), len(y))
        same = next((i for i in range(n) if x[i] != y[i]), n)
        print(f"common prefix {same}/{n}")


if __name__ == "__main__":
    main()

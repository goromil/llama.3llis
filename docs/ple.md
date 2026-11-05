# PLE tables in a separate file (`--ple`)

Qwen3.8-Flash-Next (arch `qwen4exp`) has a hashed n-gram embedding table, `per_layer_token_embd.weight`: 320,001,536 rows of 160 values, used by layer 1. It is about half of a 4-bit model file (28.8 GB in IQ4_NL, 54.4 GB in Q8_0, 102.4 GB in BF16). llama.cpp keeps it on disk and reads only the rows each batch needs, so it costs disk space and download time, not RAM or VRAM.

The table can live in its own GGUF. Then one copy serves every quant, and a model file can ship without it.

## Usage

```sh
llama-server -m Qwen3.8-Flash-Next-Gyro-M-TQ2_0-noPLE.gguf --ple Qwen3.8-Flash-Next-PLE-Q8_0.gguf
```

- `--ple FNAME` (also `-mp`, `--model-ple`; env `LLAMA_ARG_PLE`) opens the file as one more model file. Each tensor in it replaces the tensor of the same name in the model, or supplies it if the model file does not have it. Only lookup tables (`get_rows`) can be replaced, and the shape must match.
- If the model file has its own table, that table is not read.
- `--ple` turns on `--ngram-on-disk`: the table is never loaded into RAM or VRAM. Keep the file on a fast local SSD.
- Every non-`general.*` key in the PLE file (the `qwen4exp.ple.*` keys and `qwen4exp.embedding_length_per_layer_input`) must have the same type and value as in the model, else the load stops. These keys define the hashing, so a table made for another model would give wrong rows without any error. llama.cpp checks the keys, not the table contents: a fine-tune that retrains the table needs its own file.
- A model file without the table loads only with `--ple`. Without it the load stops with `this model file has no PLE n-gram table`.
- A draft model (`-md`) does not get the PLE file. MTP heads do not use the table.
- `llama-bench` takes `--ple <file|none>` too.

## Where to get a table

[Delgon/Qwen3.8-Flash-Next-PLE-GGUF](https://huggingface.co/Delgon/Qwen3.8-Flash-Next-PLE-GGUF) has the base model's table in BF16, Q8_0 and IQ4_NL. Its keys match every Qwen3.8-Flash-Next GGUF we checked, including the Gyro, Gyro-Coder and Gyro abliterated files. Pick the precision you want; the full Gyro files ship IQ4_NL (Gyro-S) and Q8_0 (Gyro-M, Gyro-L, Gyro-Coder).

## Make your own

`gguf-py/gguf/scripts/gguf_extract_ple.py` writes the table of a model to its own GGUF with the keys llama.cpp checks:

```sh
# byte copy of the model's table
python3 gguf-py/gguf/scripts/gguf_extract_ple.py model.gguf model-PLE.gguf
# convert it (best from an F32/F16/BF16 source)
python3 gguf-py/gguf/scripts/gguf_extract_ple.py model-BF16.gguf PLE-Q8_0.gguf --type q8_0
# also write the model without the table
python3 gguf-py/gguf/scripts/gguf_extract_ple.py model.gguf model-PLE.gguf --strip model-noPLE.gguf
```

For a split model, pass any shard: all shards are read. `--strip` always writes a single file.

## Compatibility

The `--ple` option and the file format are the same as in strix-llama.cpp. Mainline llama.cpp, LM Studio and Ollama do not support a separate PLE file: use the full model files there. Strata reads the table from any GGUF with `--ple-gguf`.

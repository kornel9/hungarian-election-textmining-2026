# Install notes — why the pins, what to install at the OS level

## Quick install

```powershell
python -m pip install -r requirements.txt
python -c "import huspacy; huspacy.download('hu_core_news_md')"
```

If this is a fresh machine and `pip install -r requirements.txt` errors out,
read the rest of this file.

## Windows-specific OS dependencies

The `requirements.txt` pins are **already** the workarounds for these issues.
If you want to upgrade past those pins, install the system dependency that
unblocks the upgrade.

| Pin | Why pinned | What unblocks an upgrade |
|---|---|---|
| `torch==2.2.2` | torch 2.3+ DLL-segfaults on this box (`shm.dll`, `c10.dll`) | Install **Visual C++ 2022 Redistributable (x64)** — https://aka.ms/vs/17/release/vc_redist.x64.exe (25 MB, one-time) |
| `transformers==4.46.3` | 4.57+ requires torch ≥ 2.6 due to CVE-2025-32434 | Upgrade torch first (see above), then `pip install -U transformers` |
| `tokenizers==0.20.3` | transformers 4.46 needs `>=0.20,<0.21` | Tied to transformers — upgrades together |
| `sentencepiece==0.1.99` | 0.2.x segfaults on `Load()` (Anaconda + Windows) | None known on Anaconda Python 3.11; works fine outside Anaconda |
| `protobuf<5` | sentencepiece's `_pb2.py` outdated vs protobuf 5+ | Bump after upgrading sentencepiece |

## Required environment variables

These are set automatically by `src/sentiment.py`, `src/absa.py`, `src/topics.py`
at module import. If you import the model code another way, set them yourself:

```powershell
$env:KMP_DUPLICATE_LIB_OK = "TRUE"           # Anaconda libomp ↔ torch libomp clash
$env:PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION = "python"  # sentencepiece pb2 fallback
```

## Anthropic API key (optional — for B3 LLM stance verifier)

Either set the env var:
```powershell
setx ANTHROPIC_API_KEY "sk-ant-api03-..."
```
…or drop the key into a project-local file:
```powershell
# Reads the registry-stored key (set via setx) and writes it to disk without
# echoing it. The `.gitignore` excludes this file from any future git commit.
[Environment]::GetEnvironmentVariable("ANTHROPIC_API_KEY","User") |
    Out-File -Encoding ascii -NoNewline ".anthropic_key"
```

## Friend with a GPU?

Use `requirements_gpu.txt` instead — it has clean, modern versions and no
Windows workarounds. See its top-of-file comment for setup steps.

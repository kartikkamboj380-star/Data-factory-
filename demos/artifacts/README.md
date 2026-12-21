# Dataset artifacts (public copies)

The full generated datasets from the recorded runs, compressed for GitHub
(GitHub rejects any single file over 100 MB, and the raw work directories
hold ~740 MB of intermediate stage files that are fully regenerable by
re-running the jobs).

| file | contents | sha256 |
|---|---|---|
| `demo-100mb-dataset.tar.gz` (65 MB) | Main demo export: `data-00000.jsonl` (102.30 MB, 7,706 records), `data-00000.parquet` (34.21 MB), `manifest.json`, `hf/` Hugging Face layout | `562fb625dd0f65de8a9e8923e1f3c2fb4f2667fda767b0c32d3d59145053f7ce` |
| `pause-resume-dataset.tar.gz` (427 KB) | Pause/resume run export + manifest | `a02c881b1dd8b8cf0ceeb37df211193a305f4cdde5633ce06b8cf064c328e5bc` |
| `smoke-dataset.tar.gz` (173 KB) | Smoke run export + manifest | `5187f218ec28a831e21f550cfc92bbf1628fbde6e89833350ab33a1cbb383d57` |

Extract:

```bash
tar -xzf demos/artifacts/demo-100mb-dataset.tar.gz
python3 -c "import json;print(json.load(open('python-educational/manifest.json'))['records'])"
```

Intermediate stages (raw/extracted/cleaned/rejected), sqlite state and
progress logs live only in the local `workdir-*` directories (git-ignored);
their measured sizes and statistics are preserved in `demo-report.md` and
`demo-manifest.json`.

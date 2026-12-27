"""Resumable high-speed downloader for Layer-2 open-source Chinese mental-health LLMs & 2nd Judge Family.

- ModelScope models download via direct domestic network (unsetting overseas proxy for max speed).
- HuggingFace models download file-by-file via resumable `curl -fL -C - --retry 8` (immune to Python urllib3 proxy SSLEOFError).
All downloaded models are strictly archived under:
  /data/lzk/zyq_projects/Mental_health/models/external_baselines/<local_name>
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

EXTERNAL_BASELINES_ROOT = Path("/data/lzk/zyq_projects/Mental_health/models/external_baselines")

MODEL_SPECS: List[Dict[str, Any]] = [
    {
        "name": "PsyLLM-8B",
        "source": "hf",
        "repo_id": "GMLHUHE/PsyLLM-8B",
        "ignore_patterns": ["*.gguf", "*.msgpack", "*.h5", "*.ot", ".gitattributes"],
    },
    {
        "name": "SoulChat2.0-Qwen2-7B",
        "source": "ms",
        "repo_id": "YIRONGCHEN/SoulChat2.0-Qwen2-7B",
        "ignore_patterns": ["*.gguf"],
    },
    {
        "name": "MindChat-Qwen2-4B",
        "source": "ms",
        "repo_id": "X-D-Lab/MindChat-Qwen2-4B",
        "ignore_patterns": ["*.gguf"],
    },
    {
        "name": "EmoLLM-Qwen2-7B",
        "source": "ms",
        "repo_id": "aJupyter/EmoLLM_Qwen2-7B-Instruct_lora",
        "ignore_patterns": ["*.gguf"],
    },
    {
        "name": "PsycoLLM-14B",
        "source": "hf",
        "repo_id": "MindIntLab/PsycoLLM",
        "ignore_patterns": ["*.gguf", "*.msgpack", "*.h5", "*.ot", ".gitattributes"],
    },
    {
        "name": "CBT-LLM-Baichuan7B",
        "source": "hf",
        "repo_id": "Hongbin37/CBT-LLM",
        "ignore_patterns": ["*.gguf", "*.msgpack", "*.h5", "*.ot", ".gitattributes"],
    },
    {
        "name": "Mistral-Small-24B-Instruct-2501",
        "source": "ms",
        "repo_id": "mistralai/Mistral-Small-24B-Instruct-2501",
        "ignore_patterns": ["consolidated.safetensors", "*.gguf"],
    },
]


def _hf_list_files(repo_id: str) -> List[Dict[str, Any]]:
    url = f"https://huggingface.co/api/models/{repo_id}?blobs=true"
    out = subprocess.check_output(["curl", "-fsSL", "--retry", "5", url], text=True)
    data = json.loads(out)
    return data.get("siblings", [])


def _hf_curl_download(repo_id: str, target_dir: Path, ignore_patterns: List[str]) -> None:
    siblings = _hf_list_files(repo_id)
    for sib in siblings:
        rf = sib["rfilename"]
        if any(fnmatch.fnmatch(rf, pat) for pat in ignore_patterns):
            continue
        expected_sz = int(sib.get("size") or 0)
        dst = target_dir / rf
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and expected_sz > 0 and dst.stat().st_size == expected_sz:
            print(f"  [hf-curl] OK {rf} ({expected_sz / (1024**2):.1f} MB)", flush=True)
            continue
        url = f"https://huggingface.co/{repo_id}/resolve/main/{rf}"
        print(f"  [hf-curl] GET {rf} ({expected_sz / (1024**2):.1f} MB) ...", flush=True)
        cmd = [
            "curl", "-fL", "-C", "-", "--retry", "10", "--retry-delay", "3",
            "--connect-timeout", "20", "--speed-limit", "10240", "--speed-time", "45",
            "-o", str(dst), url,
        ]
        for attempt in range(1, 8):
            rc = subprocess.run(cmd).returncode
            if rc == 0 and (expected_sz == 0 or dst.stat().st_size == expected_sz):
                break
            print(f"  [hf-curl] Retry {attempt}/7 for {rf} (rc={rc}, cur={dst.stat().st_size if dst.exists() else 0}/{expected_sz})", flush=True)
            time.sleep(3)
        if expected_sz > 0 and (not dst.exists() or dst.stat().st_size != expected_sz):
            raise RuntimeError(f"Incomplete download for {repo_id}/{rf}: {dst.stat().st_size if dst.exists() else 0}/{expected_sz}")


def download_one(spec: Dict[str, Any], force: bool = False) -> None:
    target_dir = EXTERNAL_BASELINES_ROOT / spec["name"]
    target_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    print(f"[download] START {spec['name']} ({spec['source']}:{spec['repo_id']}) -> {target_dir}", flush=True)

    if spec["source"] == "hf":
        _hf_curl_download(spec["repo_id"], target_dir, spec.get("ignore_patterns") or [])
    elif spec["source"] == "ms":
        # Direct domestic connection for ModelScope (strip overseas proxy vars!)
        for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
            os.environ.pop(k, None)
        from modelscope.hub.snapshot_download import snapshot_download as ms_snapshot_download

        ms_snapshot_download(
            model_id=spec["repo_id"],
            local_dir=str(target_dir),
            ignore_patterns=spec.get("ignore_patterns") or [],
            max_workers=4,
        )
    else:
        raise ValueError(f"Unknown source: {spec['source']}")

    dt = time.monotonic() - t0
    size_gb = sum(p.stat().st_size for p in target_dir.rglob("*") if p.is_file()) / (1024**3)
    print(f"[download] DONE {spec['name']} ({size_gb:.2f} GB in {dt:.1f}s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="all")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    wanted = None if args.models.strip().lower() == "all" else {x.strip() for x in args.models.split(",") if x.strip()}
    for spec in MODEL_SPECS:
        if wanted is not None and spec["name"] not in wanted:
            continue
        for attempt in range(1, 4):
            try:
                download_one(spec, force=args.force)
                break
            except Exception as e:
                print(f"[download] ERROR {spec['name']} attempt {attempt}/3: {e}", flush=True)
                if attempt == 3:
                    raise
                time.sleep(5)


if __name__ == "__main__":
    main()

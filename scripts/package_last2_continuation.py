"""Create and exercise one standalone development-candidate ZIP."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

from last2_continuation_audit import ROOT, sha256_file as sha

TEMPLATE = ROOT / "packages/carrier_embedder"
NAME = "MyCarrier_Last2_Continuation_Candidate"


def replace(text, old, new, times):
    if text.count(old) != times:
        raise ValueError(f"Standalone template no longer matches {old!r}")
    return text.replace(old, new)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build(run, output):
    lock = json.loads((run / "proxy-operating-lock.json").read_text())
    complete = json.loads((run / "completed.json").read_text())
    selected = complete["selected"]
    epoch = selected["epoch"]
    file = "last2-continuation-epoch-%03d.pt" % epoch
    if (selected["sha256"] != lock["checkpoint_sha256"] or selected["checkpoint"] != lock["checkpoint"]
            or selected["validation"]["score_threshold"] != lock["candidate_threshold"]
            or sha(run / "config.json") != lock["config_sha256"]
            or lock["threshold_source"] != "validation"
            or not complete["fresh_val_vector_equality"] or not complete["frozen_prefix_unchanged"]):
        raise ValueError("Cannot package a candidate outside the verified operating lock")
    if not (run / "proxy-results.json").is_file():
        raise ValueError("Finish the sealed Proxy evaluation before packaging")
    destination = output / NAME
    destination.mkdir(parents=True, exist_ok=False)
    for item in ("requirements.txt", "third_party/DINOV2_LICENSE.txt", "third_party/UPSTREAM_MODEL_LICENSE_METADATA.json"):
        (destination / item).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(TEMPLATE / item, destination / item)
    prior = json.loads((TEMPLATE / "config.json").read_text())
    code = (TEMPLATE / "embedder.py").read_text()
    if sha(TEMPLATE / "embedder.py") != "f9bffde88704a7f4127806059c7cba344bf154af85bc1efa947b750fd07e45bd":
        raise ValueError("Portable embedder template differs from verified original")
    replacements = [
        (prior["checkpoint_sha256"], lock["checkpoint_sha256"], 1),
        (prior["model_state_sha256"], lock["model_state_sha256"], 1),
        ("'epoch': 3,", f"'epoch': {epoch},", 1),
        ("payload.get('epoch') != 3", f"payload.get('epoch') != {epoch}", 1),
        ("weights/epoch-003.pt", "weights/" + file, 2),
        ("fixed Last2 epoch3 checkpoint", f"Last2 continuation epoch{epoch} checkpoint", 1),
        ("fixed service model", "sealed development candidate", 1),
        ("last2-seed42-epoch3-", f"last2-continuation-seed42-epoch{epoch}-", 1),
    ]
    for old, new, expected in replacements:
        code = replace(code, old, new, expected)
    (destination / "embedder.py").write_text(code)
    checker = (TEMPLATE / "verify_package.py").read_text()
    (destination / "verify_package.py").write_text(replace(checker, "weights/epoch-003.pt", "weights/" + file, 1))
    config = dict(prior, checkpoint_sha256=lock["checkpoint_sha256"], model_state_sha256=lock["model_state_sha256"],
                  model=dict(prior["model"], epoch=epoch))
    write_json(destination / "config.json", config)
    write_json(destination / "deployment_policy.json", {"status": "development_candidate",
               "score": "top1 cosine", "registration": "two photos, unit embeddings with L2-normalized mean",
               "score_threshold": lock["candidate_threshold"], "threshold_source": "v2 Validation only",
               "checkpoint_sha256": lock["checkpoint_sha256"], "physical_test_complete": False})
    base = ROOT / "datasets/phase7-model-base"
    sources = {
        "weights/" + file: (run / lock["checkpoint"], lock["checkpoint_sha256"]),
        "weights/dinov2-base/model.safetensors": (base / "model.safetensors", prior["backbone_weights_sha256"]),
        "weights/dinov2-base/config.json": (base / "config.json", prior["backbone_config_sha256"]),
    }
    for path, (source, digest) in sources.items():
        if sha(source) != digest:
            raise ValueError(f"Model source fingerprint differs: {path}")
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if sha(target) != digest:
            raise ValueError(f"Copied weights differ: {path}")
    (destination / "training").mkdir()
    shutil.copyfile(run / "config.json", destination / "training/config.json")
    shutil.copyfile(run / "completed.json", destination / "training/completed.json")
    (destination / "MODEL_SOURCE.md").write_text(
        f"# Model source\n\nLast2 continuation epoch {epoch}, seed 42. Parent Last2 checkpoint SHA-256 "
        f"`{lock['baseline_checkpoint_sha256']}`. DINOv2 Base revision "
        f"`{config['model']['backbone_revision']}` and upstream Apache-2.0 license are bundled.\n")
    write_json(destination / "VERIFICATION.json", {"selected_epoch": epoch, "checkpoint_sha256": lock["checkpoint_sha256"],
               "full_state_sha256": lock["model_state_sha256"], "split_sha256": lock["split_sha256"],
               "fresh_mps_validation_vector_equality": True, "independent_physical_test_executed": False})
    (destination / "README.md").write_text(f"""# MyCarrier Last2 추가 학습 후보

기존 Last2 seed42 epoch3에서 5 epoch 추가 학습했고, Validation에서 추가 학습 epoch {epoch}를 선택했습니다.
독립 실물 평가는 대기 중입니다. 개발용 모델 ID로 분리해 실험하세요. 이 모델을 사용할 때 Gallery도 이 모델로 새로 임베딩합니다.

압축을 푼 폴더에서 Python 3.12 가상환경을 열고 검증을 실행합니다.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python verify_package.py --device cpu
```

Linux에서는 위 requirements 설치 전에 [공식 PyTorch 2.8.0 안내](https://pytorch.org/get-started/previous-versions/)에 따라 CPU 또는 호환 CUDA 휠을 선택할 수 있습니다.
CUDA 서버의 확인 명령은 `python verify_package.py --device cuda:0`입니다. 명시한 장치가 없으면 오류를 반환합니다.

```python
from embedder import CarrierEmbedder
encoder = CarrierEmbedder(device="cpu")
vector = encoder.embed("carrier.jpg")
```

출력은 기존 RGB/resize 256/center crop 224/ImageNet 전처리를 거친 L2 단위 float32 128차원 벡터입니다.
사진 2장을 각각 임베딩한 뒤 평균을 L2 정규화해 Gallery prototype을 만들고 Query와 코사인 비교를 합니다.
기록된 개발용 후보 임계값은 `{lock['candidate_threshold']}`입니다. 이 값은 `deployment_policy.json`에 있으며 v2 Validation에서 고정했습니다.
SHA는 `MANIFEST.sha256`과 함께 확인하세요. ZIP에는 선택 가중치 하나와 복원에 필요한 Base, 설정, 코드가 들어 있습니다.
""")
    files = {p.relative_to(destination).as_posix(): sha(p) for p in sorted(destination.rglob("*")) if p.is_file()}
    (destination / "MANIFEST.sha256").write_text("".join(f"{h}  {p}\n" for p, h in files.items()))
    archive = output / (NAME + ".zip")
    with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=3) as zipf:
        for path in sorted(set(files) | {"MANIFEST.sha256"}):
            zipf.write(destination / path, arcname=f"{NAME}/{path}")
    extracted = output / "extracted"
    extracted.mkdir()
    with ZipFile(archive) as zipf:
        if zipf.testzip() is not None:
            raise ValueError("Candidate ZIP CRC mismatch")
        zipf.extractall(extracted)
    root = extracted / NAME
    if sha(root / "MANIFEST.sha256") != sha(destination / "MANIFEST.sha256"):
        raise ValueError("Extracted manifest differs")
    for path, digest in files.items():
        if sha(root / path) != digest:
            raise ValueError(f"Extracted member differs: {path}")
    # Load only the package import path and forbid outbound connections.
    smoke = '''
from pathlib import Path
import os, runpy, socket, sys
root = Path.cwd()
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
def reject(*args, **kwargs): raise RuntimeError("unexpected network access")
socket.socket.connect = socket.create_connection = reject
sys.path.insert(0, str(root))
sys.argv = ["verify_package.py", "--device", "cpu"]
runpy.run_path(str(root / "verify_package.py"), run_name="__main__")
'''
    result = subprocess.run([sys.executable, "-I", "-B", "-c", smoke], cwd=root, text=True,
                            capture_output=True, check=True)
    receipt = {"zip_sha256": sha(archive), "zip_bytes": archive.stat().st_size, "zip_members": len(files) + 1,
               "archive_crc_and_extracted_sha_verified": True, "checkpoint_sha256": lock["checkpoint_sha256"],
               "device_smoke": json.loads(result.stdout)}
    write_json(output / "receipt.json", receipt)
    (output / (archive.name + ".sha256")).write_text(f"{receipt['zip_sha256']}  {archive.name}\n")
    print(receipt, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    build(args.run, args.output)

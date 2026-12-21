import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
downloads = Path(sys.argv[1])

archives = {
    "day3-sft-baseline.zip":
        "28622339d8504316e630a1248f8ea37454363125a35e060d8ba209ae5d500f7f",
    "day5-dpo-training.zip":
        "9b4b9f81ec97dec2b37bcb14305a9b85a7b7fc480d37324b39568b3663a45c76",
    "day5-dpo-validation.zip":
        "16ea18f7e38cea90ddcfe2ee9d5d5e4d394a91307d31f0d8c2db74488edce6aa"
}

files = {}

for filename, expected in archives.items():

    path = downloads / filename

    assert path.is_file(), f"Missing: {filename}"

    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    if filename == "day3-sft-baseline.zip":

        checkpoint_manifest = json.loads(
            (ROOT / "results/sft_checkpoint_manifest.json").read_text()
        )

        assert len(checkpoint_manifest) == 6

        with ZipFile(path) as archive:

            assert archive.testzip() is None

            for name, metadata in checkpoint_manifest.items():

                member = f"checkpoints/sft-baseline/{name}"

                assert archive.namelist().count(member) == 1

                content = archive.read(member)

                assert len(content) == metadata["size_bytes"]

                assert hashlib.sha256(
                    content
                ).hexdigest() == metadata["sha256"], member

                files[member] = content

        print("Original SFT archive checksum match:", digest == expected)
        print("SFT checkpoint files verified: 6/6")
        print("Additional archive files excluded: PASS")

        continue

    assert digest == expected, f"Checksum mismatch: {filename}"

    with ZipFile(path) as archive:

        assert archive.testzip() is None

        for name in archive.namelist():

            if name.startswith((
                "checkpoints/sft-baseline/",
                "checkpoints/dpo-adapter/"
            )) or name in (
                "results/dpo_reference_logits.npz",
                "results/dpo_reference_probes.json"
            ):
                if not name.endswith("/"):
                    assert name not in files
                    files[name] = archive.read(name)

    print(f"{filename}: PASS")

manifest = json.loads(
    (ROOT / "results/dataset_manifest.json").read_text()
)

for split, count in [
    ("validation", 50),
    ("held_out", 20)
]:
    metadata = manifest["files"][split]
    path = ROOT / metadata["path"]

    content = path.read_bytes()

    assert hashlib.sha256(
        content
    ).hexdigest() == metadata["sha256"]

    assert len(content.splitlines()) == count

    files[f"{split}.jsonl"] = content

    print(f"{split}: PASS ({count} records)")

for folder in ["sft-baseline", "dpo-adapter"]:
    for filename in [
        "adapter_model.safetensors",
        "adapter_config.json",
        "tokenizer.json"
    ]:
        assert f"checkpoints/{folder}/{filename}" in files

assert "results/dpo_reference_logits.npz" in files
assert "results/dpo_reference_probes.json" in files

assert not any("train.jsonl" in name for name in files)

checksums = {
    name: hashlib.sha256(content).hexdigest()
    for name, content in files.items()
}

output = downloads / "evaluation-inputs.zip"

with ZipFile(output, "w", ZIP_DEFLATED) as archive:

    for name, content in files.items():
        archive.writestr(name, content)

    archive.writestr(
        "eval_inputs.json",
        json.dumps(checksums, indent=2)
    )

with ZipFile(output) as archive:

    assert archive.testzip() is None

    for name, expected in checksums.items():
        assert hashlib.sha256(
            archive.read(name)
        ).hexdigest() == expected

print("\nSFT checkpoint included: PASS")
print("DPO checkpoint included: PASS")
print("Reference inference evidence included: PASS")
print("Training dataset excluded: PASS")
print("Archive integrity: PASS")

print("Archive:", output)
print("Files packaged:", len(files) + 1)
print("Size MiB:", round(output.stat().st_size / 2**20, 3))
print("SHA-256:", hashlib.sha256(output.read_bytes()).hexdigest())

print("Evaluation input preparation: PASS")

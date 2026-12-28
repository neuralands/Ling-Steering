import argparse
import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile


ROOT = Path(__file__).resolve().parent


def package(name):
    key = f"{name.upper()}_PACKAGE_DIR"
    if path := os.environ.get(key):
        return Path(path).resolve(strict=True)
    spec = importlib.util.find_spec(name)
    if not spec or not spec.origin:
        raise SystemExit(f"Set {key} to the {name} package directory")
    return Path(spec.origin).resolve().parent


def verify(path, expected):
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"Missing or incompatible source: {path}")


def update_image_hooks(data):
    data = re.sub(rb"\balpha\d+[a-z]?\b", b"steering_pipeline", data)
    data = re.sub(rb"_alpha\d+[a-z]?_(phase|limit)\b", rb"_steering_\1", data)
    return (data.replace(b"alpha_settings", b"steering_settings")
                .replace(b"alpha_stream", b"steering_stream")
                .replace(b"air_recheck", b"steering_runtime")
                .replace(b"ALPHA_TP4_", b"STEERING_TP4_"))


def prepare_engine(profile, target):
    files = json.loads((profile / "sources.json").read_text())
    image = Path("/opt/ling") / profile.name / "python"
    use_image = (image / "sglang").is_dir() and not os.getenv("SGLANG_PACKAGE_DIR")
    source = image / "sglang" if use_image else package("sglang")
    if target.is_relative_to(source):
        raise SystemExit("Choose a destination outside the SGLang package")

    helpers = image if use_image else package("vllm") / "third_party/flash_linear_attention/ops"
    for name, hashes in files.items():
        if name.startswith("rc_"):
            path = helpers / (name if use_image else name.removeprefix("rc_"))
            verify(path, hashes["after" if use_image else "before"])
            shutil.copyfile(path, target / name)
        elif not use_image and hashes["before"] is not None:
            verify(source / name.removeprefix("sglang/"), hashes["before"])

    ignore = shutil.ignore_patterns(".git*", "__pycache__", "*.pyc", ".claude", ".agents")
    shutil.copytree(source, target / "sglang", ignore=ignore)
    if use_image:
        for name in files:
            path = target / name
            data = path.read_bytes()
            updated = update_image_hooks(data)
            if updated != data:
                path.write_bytes(updated)
    else:
        subprocess.run(
            ["git", "apply", "--no-index", "--whitespace=nowarn", str(profile / "engine.patch")],
            cwd=target, check=True,
            env={**os.environ, "GIT_CEILING_DIRECTORIES": str(target.parent)},
        )
    for name, hashes in files.items():
        verify(target / name, hashes["after"])
    print(f"Verified {len(files)} engine sources for {profile.name}")


def prepare_steering(profile, target):
    for path in [*profile.glob("*.py"), profile / "steering.json", profile / "steering.safetensors"]:
        shutil.copyfile(path, target / path.name)
    extension = target / ("_steering_ids" + sysconfig.get_config_var("EXT_SUFFIX"))
    subprocess.run(
        [os.environ.get("CC", "cc"), "-O3", "-shared", "-fPIC",
         "-I" + sysconfig.get_path("include"), "steering_ids.c", "-o", str(extension)],
        cwd=profile, check=True,
    )
    subprocess.run([sys.executable, "-B", "-c", "import _steering_ids"], cwd=target, check=True)


def prepare(profile, dest):
    if dest.exists() or dest.is_symlink():
        raise SystemExit(f"Choose a new directory: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "runtime"
        stage.mkdir(mode=0o700)
        (stage / "python").mkdir()
        (stage / "steering").mkdir()
        prepare_engine(profile, stage / "python")
        prepare_steering(profile, stage / "steering")
        shutil.copy(profile / "serve.sh", stage)
        shutil.copytree(ROOT / "legal", stage / "legal")
        stage.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("air", "flash"))
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(ROOT / args.model, args.destination.absolute())

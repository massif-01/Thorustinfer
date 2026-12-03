"""Build a Thor model overlay from the released Flash Next CUDA sources, offline."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from thorustinfer_build.common.files import file_hash, write_json
from thorustinfer_build.packaging.compact import write_shard
from thorustinfer_build.packaging.publication import AssetReader, source_path, staged_directory


def thor_source(reader, asset):
    raw = reader.read(asset)
    # The released radix histogram uses uint64_t (unsigned long on Linux AArch64).
    # CUDA exposes the 64-bit integer atomicAdd overload for unsigned long long.
    if asset["sha256"] in {
        "018847ccf480ccc29623193dfc01d16aa084d977424522a2e4fc74e3a93d0fb6",
        "b13029d14691e67b8d54e36658d88ed4c6bb39dbfeda3cf1493f5051ebdc7323",
    }:
        raw = raw.replace(
            b"extern __shared__ __align__(1024) uint64_t hist[];",
            b"static_assert(sizeof(uint64_t) == sizeof(unsigned long long));\n"
            b"  extern __shared__ __align__(1024) unsigned long long hist[];",
        )
    return raw


def build(descriptor, original, output, tilelang, nvcc, jobs):
    model = json.loads(descriptor.read_bytes())
    package_file = original / "package.json"
    digest = file_hash(package_file)
    package = json.loads(package_file.read_bytes())
    if digest != model["execution_package"] or any(
        package[key] != model[key] for key in ("architecture", "compute_policy")
    ):
        raise ValueError("Model and execution package do not match")
    if (package["architecture"], package["compute_policy"], package["target"]) != (
        "flash_next",
        "int8_quality",
        "sm_87",
    ) or model["metadata"]["target"] != "sm_87":
        raise ValueError("Expected a Flash Next SM87 int8_quality package")
    original = original.resolve()
    bindings = package["bindings"]
    registry = source_path(original, bindings["file"])
    if file_hash(registry) != bindings["sha256"]:
        raise ValueError("Flash Next binding registry digest mismatch")

    version = subprocess.check_output([nvcc, "--version"], text=True).strip().splitlines()[-1]
    reader = AssetReader(original)
    catalog = package["catalog"]
    definitions = catalog["definitions"]
    old_assets = catalog["assets"]
    with staged_directory(output) as stage, tempfile.TemporaryDirectory(dir=stage.parent) as tmp:
        work = Path(tmp)
        packages = stage / "cache/packages"
        packed = packages / "building"
        packed.mkdir(parents=True)
        sources = sorted({d["source"] for d in definitions})

        def compile_unit(index):
            source = work / f"{index}.cu"
            binary = source.with_suffix(".cubin")
            source.write_bytes(thor_source(reader, old_assets[index]))
            subprocess.run(
                [
                    nvcc,
                    "--cubin",
                    "-arch=sm_110a",
                    "-std=c++20",
                    "-O3",
                    "--expt-relaxed-constexpr",
                    f"-I{tilelang / 'src'}",
                    f"-I{tilelang / '3rdparty/cutlass/include'}",
                    str(source),
                    "-o",
                    str(binary),
                ],
                check=True,
            )
            return index, binary.read_bytes()

        first, binary = compile_unit(sources[0])
        compiled = {first: binary}
        with ThreadPoolExecutor(jobs) as pool:
            compiled.update(pool.map(compile_unit, sources[1:]))

        assets, indices, tensors = [], {}, []

        def intern(raw):
            key = hashlib.sha256(raw).hexdigest()
            if key not in indices:
                path = work / key
                path.write_bytes(raw)
                indices[key] = len(assets)
                assets.append(dict(file="assets.safetensors", tensor=key, sha256=key))
                tensors.append(
                    dict(
                        name=key,
                        dtype="U8",
                        shape=[len(raw)],
                        segments=[(path, 0, len(raw))],
                        sha256=key,
                    )
                )
            return indices[key]

        for definition in definitions:
            binary = compiled[definition["source"]]
            symbol = b".text." + definition["symbol"].encode() + b"\x00"
            if binary[:4] != b"\x7fELF" or symbol not in binary:
                raise ValueError(f"Missing CUDA entry point {definition['symbol']}")
            definition["module"] = intern(binary)
            definition["source"] = intern((work / f"{definition['source']}.cu").read_bytes())
            definition["host_abi"] = intern(reader.read(old_assets[definition["host_abi"]]))
        catalog["assets"] = assets
        write_shard(packed / "assets.safetensors", tensors)
        shutil.copyfile(registry, packed / bindings["file"])
        for name in ("LICENSE", "COPYING", "THIRD_PARTY_NOTICES.md"):
            shutil.copyfile(original / name, packed / name)
        with (packed / "THIRD_PARTY_NOTICES.md").open("a") as notices:
            notices.write(
                "\nThorustinfer, 2026-12-03. Recompiled the Flash Next CUDA kernels for SM110a "
                "and adapted the 64-bit shared histogram type for CUDA atomic addition. "
                "The compiled sources are included in assets.safetensors.\n"
            )
        package["target"] = model["metadata"]["target"] = "sm_110a"
        package["toolchain"].update(source_execution_digest=digest, nvcc=version)
        write_json(packed / "package.json", package)
        new_digest = file_hash(packed / "package.json")
        packed.rename(packages / new_digest)
        model["execution_package"] = new_digest
        write_json(stage / "cache/model.json", model)
    return new_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("descriptor", type=Path, help="Upstream cache/model.json")
    parser.add_argument("package", type=Path, help="Extracted upstream execution package")
    parser.add_argument("output", type=Path, help="New overlay directory")
    parser.add_argument(
        "--tilelang", type=Path, required=True, help="TileLang wheel's tilelang directory"
    )
    parser.add_argument("--nvcc", default="nvcc")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    print(
        build(
            args.descriptor,
            args.package,
            args.output,
            args.tilelang.resolve(),
            args.nvcc,
            args.jobs,
        )
    )


if __name__ == "__main__":
    main()

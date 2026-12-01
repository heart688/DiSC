"""Import official split files and open their arrays without rewriting values."""

import shutil
import struct
import zipfile

import numpy as np

from .common import atomic_path, digest, read, save, stage_lock


SPLITS = ("train", "val", "test")


def part_path(root, domain, split):
    return root / domain / f"{split}.npz"


def array(path, key):
    """Memory-map a stored NPZ member. Compressed NPZ members use NumPy's loader."""
    with zipfile.ZipFile(path) as archive:
        member = archive.getinfo(f"{key}.npy")
    if member.compress_type != zipfile.ZIP_STORED:
        with np.load(path, allow_pickle=False) as source:
            return source[key]
    with path.open("rb") as stream:
        stream.seek(member.header_offset)
        header = stream.read(30)
        if header[:4] != b"PK\x03\x04":
            raise ValueError(f"{path}: invalid ZIP local header")
        name, extra = struct.unpack_from("<2H", header, 26)
        stream.seek(name + extra, 1)
        version = np.lib.format.read_magic(stream)
        shape, fortran, dtype = np.lib.format._read_array_header(stream, version)
        offset = stream.tell()
    if dtype.kind != "f" or np.prod(shape, dtype=np.int64) * dtype.itemsize != member.file_size - (
        offset - member.header_offset - 30 - name - extra
    ):
        raise ValueError(f"{path}: invalid floating-point member {key}")
    return np.memmap(path, mode="r", offset=offset, dtype=dtype, shape=shape, order="F" if fortran else "C")


def check_partition(path, spec, split):
    frozen = spec["partitions"][split]
    sha = digest(path)
    if "sha256" not in frozen or sha == frozen["sha256"]:
        match = "synthetic" if "sha256" not in frozen else "sha256"
    elif "zip_members" in frozen:
        with zipfile.ZipFile(path) as archive:
            for name, expected in frozen["zip_members"].items():
                member = archive.getinfo(name)
                if (member.file_size, f"{member.CRC:08x}") != (expected["bytes"], expected["crc32"]):
                    raise ValueError(f"{path}: {name} differs from the official archive")
                with archive.open(member) as stream:
                    while stream.read(8 << 20):
                        pass  # ZIP verifies the member CRC as the stream reaches EOF.
        match = "official ZIP member sizes and CRC32"
    else:
        raise ValueError(f"{path}: SHA-256 {sha}, expected {frozen['sha256']}")
    shape = (frozen["windows"], 12, spec["nodes"], spec["source_features"])
    for key in ("x", "y"):
        member = array(path, key)
        if member.shape != shape or member.dtype != np.dtype(spec["dtype"]):
            raise ValueError(f"{path}: {key} must be {shape} with dtype {spec['dtype']}")
    return {"sha256": sha, "official_match": match, "shape": list(shape), "dtype": spec["dtype"]}


def file_stamp(path):
    info = path.stat()
    return [info.st_size, info.st_mtime_ns, info.st_dev, info.st_ino]


def import_split(root, domain, spec, split, source):
    path = part_path(root, domain, split)
    receipt = path.with_suffix(".json")
    with stage_lock(path.parent):
        if path.exists():
            result = check_partition(path, spec, split)
        elif source.is_dir():
            with atomic_path(path) as tmp:
                shutil.copyfile(source / path.name, tmp)
                result = check_partition(tmp, spec, split)
        elif source.suffix.lower() == ".zip":
            with zipfile.ZipFile(source) as archive:
                matches = [name for name in archive.namelist() if name.rsplit("/", 1)[-1] == path.name]
                if len(matches) != 1:
                    raise ValueError(f"{source}: expected one {path.name} member")
                with atomic_path(path) as tmp, archive.open(matches[0]) as incoming, tmp.open("wb") as output:
                    shutil.copyfileobj(incoming, output, 8 << 20)
                    output.flush()
                    result = check_partition(tmp, spec, split)
        elif source.is_file() and source.suffix.lower() == ".npz":
            with atomic_path(path) as tmp:
                shutil.copyfile(source, tmp)
                result = check_partition(tmp, spec, split)
        else:
            raise ValueError(f"Supply a dataset ZIP, one NPZ, or a split directory. Got {source}")
        save(receipt, {**result, "file_stamp": file_stamp(path)})
    return result


def checked_input(root, domain, spec, split):
    path = part_path(root, domain, split)
    receipt = path.with_suffix(".json")
    if not path.is_file() or not receipt.is_file():
        raise ValueError(f"Run prepare for {domain} {split} first")
    result = read(receipt)
    expected = spec["partitions"][split]
    shape = [expected["windows"], 12, spec["nodes"], spec["source_features"]]
    if (result["file_stamp"] != file_stamp(path) or result["shape"] != shape
            or result["dtype"] != spec["dtype"]
            or ("sha256" in expected and result["sha256"] != expected["sha256"]
                and ("zip_members" not in expected or result["official_match"] != "official ZIP member sizes and CRC32"))):
        raise ValueError(f"{path} changed or belongs to a different configuration. Re-run prepare.")
    return path, result["sha256"]

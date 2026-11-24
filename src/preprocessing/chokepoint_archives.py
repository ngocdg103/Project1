"""Extract one ChokePoint release archive into a new local directory."""

import argparse
import ntpath
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import tarfile
from tempfile import TemporaryDirectory


def reserved_name(part: str):
    if hasattr(ntpath, "isreserved"):
        return ntpath.isreserved(part)
    return PureWindowsPath(part).is_reserved()


def unpack(archive: Path, target: Path):
    with tarfile.open(archive, "r:xz") as source:
        members = source.getmembers()
        seen = set()
        for member in members:
            name = PurePosixPath(member.name)
            if (not name.parts or name.is_absolute() or ".." in name.parts
                    or any(char in member.name for char in '\\:<>|"*?')
                    or any(part.endswith((".", " ")) or reserved_name(part)
                           for part in name.parts)
                    or not (member.isdir() or member.isfile())):
                raise ValueError(f"Unsafe archive member: {member.name}")
            folded = name.as_posix().casefold()
            if folded in seen:
                raise ValueError(f"Duplicate archive member: {member.name}")
            if (target / name).exists():
                raise ValueError(f"Archive member would overwrite a path: {member.name}")
            seen.add(folded)
        needed = sum(m.size for m in members if m.isfile()) + len(members) * 8192
        free = shutil.disk_usage(target).free
        if needed > free:
            raise OSError(f"Extraction needs {needed} bytes; {free} available in {target}")
        source.extractall(target, members=members, filter="data")


def extract_archive(archive: Path, destination: Path):
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".chokepoint-", dir=destination.parent) as temp:
        staged = Path(temp) / "extracted"
        staged.mkdir()
        unpack(archive, staged)
        # The original P1E session tar contains three camera tar.xz files.
        for camera_archive in sorted(staged.glob("*.tar.xz")):
            unpack(camera_archive, staged)
            camera_archive.unlink()
        if destination.exists():
            raise FileExistsError(destination)
        staged.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    extract_archive(args.archive, args.destination)


if __name__ == "__main__":
    main()

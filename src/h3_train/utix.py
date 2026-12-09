"""The `.utix` index beside a tar shard: one msgpack map per sample folder `<sample_id>/<member>`.

A row is `{iidx, offset, str_idx, keys, offsets, sizes}`, ultar's `writeRowMsgPack` layout: member
`keys[i]` of sample `str_idx` is `sizes[i]` bytes at tar position `offset + offsets[i]`."""

import os
import pathlib
import tarfile

import msgpack

ROW_KEYS = ("iidx", "offset", "str_idx", "keys", "offsets", "sizes")


def utix_row(row_index: int, sample_id: str, members: list[tarfile.TarInfo]) -> bytes:
    """One index row for a whole sample folder, whose members are in tar order.

    ultar's own indexer would split a folder into one row per member, so the row is written here."""
    paths = [pathlib.PurePosixPath(member.name) for member in members]
    assert all(len(path.parts) == 2 for path in paths), [member.name for member in members]
    assert {path.parent.name for path in paths} == {sample_id}, (sample_id, [member.name for member in members])
    offset = members[0].offset_data
    assert all(member.offset_data >= offset for member in members)
    row = dict(
        zip(
            ROW_KEYS,
            (
                row_index,
                offset,
                sample_id,
                [path.name for path in paths],
                [member.offset_data - offset for member in members],
                [member.size for member in members],
            ),
            strict=True,
        )
    )
    return msgpack.packb(row, use_bin_type=True)


def write_index(tar_path: str | pathlib.Path) -> list[str]:
    """Write `<tar_path>.utix` from the finished tar and return its sample ids in row order.

    Offsets are read back from the tar, not tracked while writing it. The rename makes a present index complete."""
    with tarfile.open(tar_path) as archive:
        members = archive.getmembers()
    assert members, tar_path
    folders: list[tuple[str, list[tarfile.TarInfo]]] = []
    for member in members:
        assert member.isfile(), member.name
        sample_id = pathlib.PurePosixPath(member.name).parent.name
        # Webdataset-style readers cut a member path at its first dot.
        assert "." not in sample_id, sample_id
        if folders and folders[-1][0] == sample_id:
            folders[-1][1].append(member)
        else:
            assert sample_id not in {folder_id for folder_id, _ in folders}, f"{tar_path}: {sample_id} is split"
            folders.append((sample_id, [member]))

    index_path = pathlib.Path(f"{tar_path}.utix")
    partial_path = index_path.with_name(f"{index_path.name}.partial")
    partial_path.write_bytes(
        b"".join(utix_row(row, sample_id, folder) for row, (sample_id, folder) in enumerate(folders))
    )
    os.replace(partial_path, index_path)
    return [sample_id for sample_id, _ in folders]


def read_index(tar_path: str | pathlib.Path) -> list[dict]:
    """Every row of `<tar_path>.utix`, in row order; a member's bytes are `os.pread(fd, size, offset + offsets[i])`."""
    with open(f"{tar_path}.utix", "rb") as stream:
        rows = list(msgpack.Unpacker(stream, raw=False))
    assert rows, tar_path
    for row_index, row in enumerate(rows):
        assert tuple(row) == ROW_KEYS, (tar_path, row_index, tuple(row))
        assert row["iidx"] == row_index, (tar_path, row_index, row["iidx"])
        assert len(row["keys"]) == len(row["offsets"]) == len(row["sizes"]), (tar_path, row_index)
    return rows

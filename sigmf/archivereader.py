# Copyright: Multiple Authors
#
# This file is part of sigmf-python. https://github.com/sigmf/SigMF
#
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Access SigMF archives without extracting them."""

import io
import json
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

from . import keys
from .archive import _detect_compression
from .error import SigMFFileError
from .hashing import calculate_sha512
from .keys import (
    SIGMF_ARCHIVE_EXTS,
    SIGMF_COLLECTION_EXT,
    SIGMF_DATASET_EXT,
    SIGMF_METADATA_EXT,
)
from .sigmffile import SigMFCollection, SigMFFile


class SigMFArchiveReader:
    """
    Access data within SigMF archive (tar, tar.gz, tar.xz, or zip) in-place.

    For uncompressed tar archives opened by path, data is memory-mapped
    directly from the archive file for efficient access. Compressed archives
    and buffer-based reading load data into memory.

    Archives containing a `.sigmf-collection` file and multiple Recordings
    are loaded as a collection: `collection` holds the `SigMFCollection`,
    `sigmffiles` holds every Recording in stream order, and `sigmffile` is
    the first Recording. For uncompressed tar collection archives opened by
    path, each Recording's data is memory-mapped directly from the archive.
    An archive with multiple
    Recordings but no collection file is rejected instead of silently
    pairing one Recording's metadata with another Recording's dataset.

    Parameters
    ----------
    name : str | bytes | PathLike, optional
        Path to archive file to access. Recognized extensions:
        .sigmf, .sigmf.gz, .sigmf.xz, .sigmf.zip
    skip_checksum : bool, optional
        Skip dataset checksum calculation.
    map_readonly : bool, optional
        Indicate whether assignments on the numpy.memmap are allowed.
    archive_buffer : buffer, optional
        Alternative buffer to read archive from.
    autoscale : bool, optional
        If dataset is in a fixed-point representation, scale samples from (min, max) to (-1.0, 1.0).

    Raises
    ------
    SigMFFileError
        Archive file does not exist or is improperly formatted.
    ValueError
        If invalid arguments.
    ValidationError
        If metadata is invalid.
    """

    def __init__(self, name=None, skip_checksum=False, map_readonly=True, archive_buffer=None, autoscale=True):
        self.collection = None
        self.sigmffiles = []
        if name is not None:
            path = Path(name)
            compression = _detect_compression(path)

            # validate extension
            name_str = str(path).lower()
            if not any(name_str.endswith(ext) for ext in SIGMF_ARCHIVE_EXTS):
                raise SigMFFileError(
                    f"Unrecognized archive extension for '{path.name}'. "
                    f"Recognized extensions: {sorted(SIGMF_ARCHIVE_EXTS)}"
                )

            member_names = self._list_zip_members(path) if compression == "zip" else self._list_tar_members(path)
            if self._is_collection_archive(member_names):
                if compression == "zip":
                    members = self._read_zip_members(path)
                    self._init_from_members(members, skip_checksum, map_readonly, autoscale)
                elif compression is not None:
                    members = self._read_tar_members(path)
                    self._init_from_members(members, skip_checksum, map_readonly, autoscale)
                else:
                    self._init_from_tar_collection_memmap(path, skip_checksum, map_readonly, autoscale)
            elif compression == "zip":
                json_contents, data_buffer, data_size_bytes = self._read_zip(path)
                self._init_from_buffer(
                    json_contents, data_buffer, data_size_bytes, skip_checksum, map_readonly, autoscale
                )
            elif compression is not None:
                # compressed tar (gz, xz) — must decompress to ram
                json_contents, data_buffer, data_size_bytes = self._read_tar(path)
                self._init_from_buffer(
                    json_contents, data_buffer, data_size_bytes, skip_checksum, map_readonly, autoscale
                )
            else:
                # uncompressed tar — memmap directly
                self._init_from_tar_memmap(path, skip_checksum, map_readonly, autoscale)

        elif archive_buffer is not None:
            # buffer-based reading already loads data into memory, so read
            # the whole archive once and inspect it from a fresh BytesIO
            raw = archive_buffer.read()
            try:
                member_names = self._list_tar_members(io.BytesIO(raw))
                is_zip = False
            except tarfile.TarError:
                member_names = self._list_zip_members(io.BytesIO(raw))
                is_zip = True
            if self._is_collection_archive(member_names):
                members = self._read_zip_members(io.BytesIO(raw)) if is_zip else self._read_tar_members(io.BytesIO(raw))
                self._init_from_members(members, skip_checksum, map_readonly, autoscale)
            elif is_zip:
                json_contents, data_buffer, data_size_bytes = self._read_zip_fileobj(io.BytesIO(raw))
                self._init_from_buffer(
                    json_contents, data_buffer, data_size_bytes, skip_checksum, map_readonly, autoscale
                )
            else:
                with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as tar_obj:
                    json_contents, data_buffer, data_size_bytes = self._read_tar_obj(tar_obj)
                self._init_from_buffer(
                    json_contents, data_buffer, data_size_bytes, skip_checksum, map_readonly, autoscale
                )

        else:
            raise ValueError("Either `name` or `archive_buffer` must be not None.")

    @staticmethod
    def _open_tar(source):
        """Open a tar archive at a path or fileobj as a context manager."""
        if isinstance(source, (str, Path)):
            return tarfile.open(source)
        return tarfile.open(fileobj=source, mode="r:*")

    @classmethod
    def _list_tar_members(cls, source):
        """List regular-file member names of a tar archive at a path or fileobj."""
        with cls._open_tar(source) as tar_obj:
            return [memb.name for memb in tar_obj.getmembers() if memb.isfile()]

    @staticmethod
    def _list_zip_members(source):
        """List regular-file member names of a zip archive at a path or fileobj."""
        with zipfile.ZipFile(source, "r") as zf:
            return [name for name in zf.namelist() if not name.endswith("/")]

    @classmethod
    def _read_tar_members(cls, source):
        """Read all regular-file members of a tar archive into a name -> bytes dict."""
        with cls._open_tar(source) as tar_obj:
            members = {}
            for memb in tar_obj.getmembers():
                if memb.isfile():
                    with tar_obj.extractfile(memb) as fid:
                        members[memb.name] = fid.read()
            return members

    @staticmethod
    def _read_zip_members(source):
        """Read all regular-file members of a zip archive into a name -> bytes dict."""
        with zipfile.ZipFile(source, "r") as zf:
            return {name: zf.read(name) for name in zf.namelist() if not name.endswith("/")}

    @staticmethod
    def _is_collection_archive(member_names):
        """
        Decide whether an archive must go through the collection reader.

        That is the case when it contains a collection file or more than
        one Recording. Duplicate SigMF member names are always an error,
        since they make metadata/dataset pairing ambiguous.
        """
        sigmf_names = [
            name
            for name in member_names
            if name.endswith((SIGMF_METADATA_EXT, SIGMF_DATASET_EXT, SIGMF_COLLECTION_EXT))
        ]
        duplicates = sorted({name for name in sigmf_names if sigmf_names.count(name) > 1})
        if duplicates:
            raise SigMFFileError(f"Archive contains duplicate SigMF files: {duplicates}")
        collection_names = [name for name in member_names if name.endswith(SIGMF_COLLECTION_EXT)]
        if len(collection_names) > 1:
            raise SigMFFileError(f"Archive contains multiple .sigmf-collection files: {collection_names}")
        meta_names = [name for name in member_names if name.endswith(SIGMF_METADATA_EXT)]
        return bool(collection_names) or len(meta_names) > 1

    @staticmethod
    def _find_member(members, desired_name):
        """Find an archive member by exact name, else by unique path suffix."""
        if desired_name in members:
            return desired_name
        matches = [name for name in members if name.endswith("/" + desired_name)]
        if len(matches) > 1:
            raise SigMFFileError(f"Archive contains multiple files matching {desired_name!r}: {matches}")
        return matches[0] if matches else None

    def _init_from_members(self, members, skip_checksum, map_readonly, autoscale):
        """Initialize from an in-memory archive containing a collection."""
        collection_names = [name for name in members if name.endswith(SIGMF_COLLECTION_EXT)]
        meta_names = [name for name in members if name.endswith(SIGMF_METADATA_EXT)]
        if not collection_names:
            raise SigMFFileError(
                f"Archive contains {len(meta_names)} Recordings but no .sigmf-collection file; "
                "refusing to guess which metadata belongs to which dataset. "
                "Add a collection file (for example with SigMFCollection.archive) to archive "
                "multiple Recordings together."
            )
        collection_metadata = json.loads(members[collection_names[0]])
        collection = SigMFCollection(metadata=collection_metadata, base_path="", skip_checksums=True)
        collection._archive_meta_bytes = {}
        collection._archive_data_sources = {}
        collection.validate()
        stream_names = collection.get_stream_names()
        if not stream_names:
            raise SigMFFileError("Collection in archive contains no streams.")
        if len(set(stream_names)) != len(stream_names):
            raise SigMFFileError(f"Collection in archive contains duplicate stream names: {stream_names}")
        streams = collection.get_collection_field(keys.STREAMS_KEY, [])

        sigmffiles = []
        referenced_meta = set()
        for stream in streams:
            stream_name = stream.get("name")
            if not stream_name:
                raise SigMFFileError(f"Collection stream without a name: {stream}")
            meta_member = self._find_member(members, stream_name + SIGMF_METADATA_EXT)
            if meta_member is None:
                raise SigMFFileError(f"Collection stream {stream_name!r} has no metadata file in archive.")
            referenced_meta.add(meta_member)
            meta_bytes = members[meta_member]
            expected_hash = stream.get("hash")
            if not skip_checksum and expected_hash:
                actual_hash = calculate_sha512(fileobj=io.BytesIO(meta_bytes))
                if actual_hash != expected_hash:
                    raise SigMFFileError(f"Calculated file hash for {meta_member} does not match collection metadata.")
            metadata = json.loads(meta_bytes)
            sigmffile = SigMFFile(metadata=metadata, autoscale=autoscale)
            sigmffile.validate()
            dataset_fn = sigmffile.get_global_field(keys.DATASET_KEY)
            meta_path = PurePosixPath(meta_member)
            if dataset_fn:
                data_member = (meta_path.parent / dataset_fn).as_posix()
                if data_member not in members:
                    data_member = self._find_member(members, dataset_fn)
            else:
                data_member = (
                    meta_path.parent / (meta_path.name[: -len(SIGMF_METADATA_EXT)] + SIGMF_DATASET_EXT)
                ).as_posix()
            if data_member is None or data_member not in members:
                raise SigMFFileError(f"Collection stream {stream_name!r} has no dataset file in archive.")
            data_bytes = members[data_member]
            offset, size_bytes = self._ncd_byte_bounds_for(sigmffile, len(data_bytes))
            sigmffile.set_data_file(
                data_buffer=io.BytesIO(data_bytes),
                skip_checksum=skip_checksum,
                offset=offset,
                size_bytes=size_bytes,
                map_readonly=map_readonly,
            )
            collection._archive_meta_bytes[stream_name] = meta_bytes
            collection._archive_streams[stream_name] = sigmffile
            sigmffiles.append(sigmffile)

        unreferenced = sorted(set(meta_names) - referenced_meta)
        if unreferenced:
            raise SigMFFileError(f"Archive contains Recordings not referenced by its collection: {unreferenced}")

        collection.metafiles = [name + SIGMF_METADATA_EXT for name in stream_names]
        self.collection = collection
        self.sigmffiles = sigmffiles
        self.sigmffile = sigmffiles[0]
        self.ndim = self.sigmffile.ndim
        self.shape = self.sigmffile.shape

    def _init_from_tar_collection_memmap(self, path, skip_checksum, map_readonly, autoscale):
        """Initialize a collection archive from an uncompressed tar using memmap."""
        with tarfile.open(path) as tar_obj:
            member_info = {m.name: m for m in tar_obj.getmembers() if m.isfile()}
            collection_names = [name for name in member_info if name.endswith(SIGMF_COLLECTION_EXT)]
            meta_names = [name for name in member_info if name.endswith(SIGMF_METADATA_EXT)]
            if not collection_names:
                raise SigMFFileError(
                    f"Archive contains {len(meta_names)} Recordings but no .sigmf-collection file; "
                    "refusing to guess which metadata belongs to which dataset. "
                    "Add a collection file (for example with SigMFCollection.archive) to archive "
                    "multiple Recordings together."
                )
            with tar_obj.extractfile(member_info[collection_names[0]]) as fid:
                collection_metadata = json.loads(fid.read())
            collection = SigMFCollection(metadata=collection_metadata, base_path="", skip_checksums=True)
            collection._archive_meta_bytes = {}
            collection._archive_data_sources = {}
            collection.validate()
            stream_names = collection.get_stream_names()
            if not stream_names:
                raise SigMFFileError("Collection in archive contains no streams.")
            if len(set(stream_names)) != len(stream_names):
                raise SigMFFileError(f"Collection in archive contains duplicate stream names: {stream_names}")
            streams = collection.get_collection_field(keys.STREAMS_KEY, [])

            entries = []
            referenced_meta = set()
            for stream in streams:
                stream_name = stream.get("name")
                if not stream_name:
                    raise SigMFFileError(f"Collection stream without a name: {stream}")
                meta_member = self._find_member(member_info, stream_name + SIGMF_METADATA_EXT)
                if meta_member is None:
                    raise SigMFFileError(f"Collection stream {stream_name!r} has no metadata file in archive.")
                referenced_meta.add(meta_member)
                with tar_obj.extractfile(member_info[meta_member]) as fid:
                    meta_bytes = fid.read()
                expected_hash = stream.get("hash")
                if not skip_checksum and expected_hash:
                    actual_hash = calculate_sha512(fileobj=io.BytesIO(meta_bytes))
                    if actual_hash != expected_hash:
                        raise SigMFFileError(
                            f"Calculated file hash for {meta_member} does not match collection metadata."
                        )
                metadata = json.loads(meta_bytes)
                sigmffile = SigMFFile(metadata=metadata, autoscale=autoscale)
                sigmffile.validate()
                dataset_fn = sigmffile.get_global_field(keys.DATASET_KEY)
                meta_path = PurePosixPath(meta_member)
                if dataset_fn:
                    data_member = (meta_path.parent / dataset_fn).as_posix()
                    if data_member not in member_info:
                        data_member = self._find_member(member_info, dataset_fn)
                else:
                    data_member = (
                        meta_path.parent / (meta_path.name[: -len(SIGMF_METADATA_EXT)] + SIGMF_DATASET_EXT)
                    ).as_posix()
                if data_member is None or data_member not in member_info:
                    raise SigMFFileError(f"Collection stream {stream_name!r} has no dataset file in archive.")
                data_info = member_info[data_member]
                entries.append((stream_name, meta_bytes, sigmffile, dataset_fn, data_info.offset_data, data_info.size))

            unreferenced = sorted(set(meta_names) - referenced_meta)
            if unreferenced:
                raise SigMFFileError(f"Archive contains Recordings not referenced by its collection: {unreferenced}")

        sigmffiles = []
        for stream_name, meta_bytes, sigmffile, dataset_fn, data_offset, data_size_bytes in entries:
            if not skip_checksum:
                data_hash = calculate_sha512(filename=path, offset=data_offset, size=data_size_bytes)
                old_hash = sigmffile.get_global_field(keys.SHA512_KEY)
                if old_hash is not None and old_hash != data_hash:
                    raise SigMFFileError("Calculated file hash does not match associated metadata.")
                sigmffile.set_global_field(keys.SHA512_KEY, data_hash)
            offset, size_bytes = self._ncd_byte_bounds_for(sigmffile, data_size_bytes)
            sigmffile.set_data_file(
                data_file=path,
                skip_checksum=True,
                offset=data_offset + offset,
                size_bytes=size_bytes,
                map_readonly=map_readonly,
            )
            # set_data_file sets DATASET_KEY for non-.sigmf-data files (e.g. .sigmf),
            # so preserve the original NCD filename or clear it
            if dataset_fn:
                sigmffile.set_global_field(keys.DATASET_KEY, dataset_fn)
            elif keys.DATASET_KEY in sigmffile.get_global_info():
                del sigmffile._metadata[SigMFFile.GLOBAL_KEY][keys.DATASET_KEY]

            collection._archive_meta_bytes[stream_name] = meta_bytes
            collection._archive_data_sources[stream_name] = (path, data_offset, data_size_bytes)
            collection._archive_streams[stream_name] = sigmffile
            sigmffiles.append(sigmffile)

        collection.metafiles = [name + SIGMF_METADATA_EXT for name in stream_names]
        self.collection = collection
        self.sigmffiles = sigmffiles
        self.sigmffile = sigmffiles[0]
        self.ndim = self.sigmffile.ndim
        self.shape = self.sigmffile.shape

    @staticmethod
    def _get_ncd_dataset_name(json_contents):
        """Return the Non-Conforming Dataset filename referenced by core:dataset, or None."""
        if json_contents is None:
            return None
        try:
            return json.loads(json_contents)[SigMFFile.GLOBAL_KEY].get(keys.DATASET_KEY)
        except (ValueError, KeyError, TypeError):
            return None

    @classmethod
    def _resolve_data_member(cls, member_names, json_contents):
        """
        Return the name of the dataset member within an archive.

        Prefers a conforming `.sigmf-data` member; otherwise falls back to the
        Non-Conforming Dataset file named by `core:dataset`, which is stored in
        the archive under its original filename.
        """
        for name in member_names:
            if name.endswith(SIGMF_DATASET_EXT):
                return name
        dataset_fn = cls._get_ncd_dataset_name(json_contents)
        if dataset_fn:
            for name in member_names:
                if name.endswith(dataset_fn):
                    return name
        return None

    def _read_tar_obj(self, tar_obj):
        """Extract metadata and data from an open tar object."""
        members = [memb for memb in tar_obj.getmembers() if memb.isfile()]

        json_contents = None
        for memb in members:
            if memb.name.endswith(SIGMF_METADATA_EXT):
                with tar_obj.extractfile(memb) as fid:
                    json_contents = fid.read()
        if json_contents is None:
            raise SigMFFileError("No .sigmf-meta file found in archive!")

        data_name = self._resolve_data_member([m.name for m in members], json_contents)
        if data_name is None:
            raise SigMFFileError("No .sigmf-data file found in archive!")

        data_member = next(m for m in members if m.name == data_name)
        with tar_obj.extractfile(data_member) as fid:
            data_buffer = io.BytesIO(fid.read())
        return json_contents, data_buffer, data_member.size

    def _read_tar(self, path):
        """Read a tar archive (possibly compressed) from disk."""
        tar_obj = tarfile.open(path)
        result = self._read_tar_obj(tar_obj)
        tar_obj.close()
        return result

    def _read_zip(self, path):
        """Read a zip archive from disk."""
        with zipfile.ZipFile(path, "r") as zf:
            return self._read_zip_obj(zf)

    def _read_zip_fileobj(self, fileobj):
        """Read a zip archive from a buffer."""
        with zipfile.ZipFile(fileobj, "r") as zf:
            return self._read_zip_obj(zf)

    def _read_zip_obj(self, zf):
        """Extract metadata and data from an open ZipFile object."""
        names = zf.namelist()

        json_contents = None
        for name in names:
            if name.endswith(SIGMF_METADATA_EXT):
                json_contents = zf.read(name)
        if json_contents is None:
            raise SigMFFileError("No .sigmf-meta file found in archive!")

        data_name = self._resolve_data_member(names, json_contents)
        if data_name is None:
            raise SigMFFileError("No .sigmf-data file found in archive!")

        raw = zf.read(data_name)
        return json_contents, io.BytesIO(raw), len(raw)

    @staticmethod
    def _ncd_byte_bounds_for(sigmffile, data_size_bytes):
        """
        Return the (offset, size) of the sample bytes within a stored dataset member.

        For Non-Conforming Datasets the stored file includes its own container
        header and trailer, described by `core:header_bytes` and
        `core:trailing_bytes`. For conforming datasets both are zero.
        """
        offset = sigmffile._get_ncd_offset()
        trailing = sigmffile.get_global_field(keys.TRAILING_BYTES_KEY, 0)
        return offset, data_size_bytes - offset - trailing

    def _ncd_byte_bounds(self, data_size_bytes):
        return self._ncd_byte_bounds_for(self.sigmffile, data_size_bytes)

    def _init_from_buffer(self, json_contents, data_buffer, data_size_bytes, skip_checksum, map_readonly, autoscale):
        """Initialize sigmffile from in-memory data."""
        self.sigmffile = SigMFFile(metadata=json_contents, autoscale=autoscale)
        self.sigmffile.validate()
        offset, size_bytes = self._ncd_byte_bounds(data_size_bytes)
        self.sigmffile.set_data_file(
            data_buffer=data_buffer,
            skip_checksum=skip_checksum,
            offset=offset,
            size_bytes=size_bytes,
            map_readonly=map_readonly,
        )
        self.sigmffiles = [self.sigmffile]
        self.ndim = self.sigmffile.ndim
        self.shape = self.sigmffile.shape

    def _init_from_tar_memmap(self, path, skip_checksum, map_readonly, autoscale):
        """Initialize sigmffile with memmap into uncompressed tar."""
        tar_obj = tarfile.open(path)
        try:
            members = [memb for memb in tar_obj.getmembers() if memb.isfile()]

            json_contents = None
            for memb in members:
                if memb.name.endswith(SIGMF_METADATA_EXT):
                    with tar_obj.extractfile(memb) as fid:
                        json_contents = fid.read()
            if json_contents is None:
                raise SigMFFileError("No .sigmf-meta file found in archive!")

            data_name = self._resolve_data_member([m.name for m in members], json_contents)
            if data_name is None:
                raise SigMFFileError("No .sigmf-data file found in archive!")

            data_member = next(m for m in members if m.name == data_name)
            data_offset = data_member.offset_data
            data_size_bytes = data_member.size
        finally:
            tar_obj.close()

        self.sigmffile = SigMFFile(metadata=json_contents, autoscale=autoscale)
        self.sigmffile.validate()

        # compute hash of data portion only (not full tar file)
        if not skip_checksum:
            data_hash = calculate_sha512(filename=path, offset=data_offset, size=data_size_bytes)
            old_hash = self.sigmffile.get_global_field(keys.SHA512_KEY)
            if old_hash is not None and old_hash != data_hash:
                raise SigMFFileError("Calculated file hash does not match associated metadata.")
            self.sigmffile.set_global_field(keys.SHA512_KEY, data_hash)

        # memmap directly into the tar file at the data offset
        offset, size_bytes = self._ncd_byte_bounds(data_size_bytes)
        self.sigmffile.set_data_file(
            data_file=path,
            skip_checksum=True,
            offset=data_offset + offset,
            size_bytes=size_bytes,
            map_readonly=map_readonly,
        )
        # set_data_file sets DATASET_KEY for non-.sigmf-data files (NCD),
        # but the tar archive path is not a dataset — clear it
        if keys.DATASET_KEY in self.sigmffile.get_global_info():
            del self.sigmffile._metadata[SigMFFile.GLOBAL_KEY][keys.DATASET_KEY]

        self.sigmffiles = [self.sigmffile]
        self.ndim = self.sigmffile.ndim
        self.shape = self.sigmffile.shape

    def __len__(self):
        if self.collection is not None:
            return len(self.sigmffiles)
        return self.sigmffile.__len__()

    def __iter__(self):
        if self.collection is not None:
            return iter(self.sigmffiles)
        return self.sigmffile.__iter__()

    def __getitem__(self, sli):
        if self.collection is not None:
            return self.sigmffiles[sli]
        return self.sigmffile.__getitem__(sli)

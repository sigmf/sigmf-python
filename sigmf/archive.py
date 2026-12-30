# Copyright: Multiple Authors
#
# This file is part of sigmf-python. https://github.com/sigmf/sigmf-python
#
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Create and extract SigMF archives."""

import io
import json
import shutil
import tarfile
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from . import keys
from .error import SigMFFileError, SigMFFileExistsError
from .keys import (
    SIGMF_ARCHIVE_EXT,
    SIGMF_ARCHIVE_EXTS,
    SIGMF_COLLECTION_EXT,
    SIGMF_COMPRESSED_EXTS,
    SIGMF_DATASET_EXT,
    SIGMF_METADATA_EXT,
)


def _detect_compression(path):
    """Detect compression type from a file path's extension(s).

    Parameters
    ----------
    path : Path
        Path to check.

    Returns
    -------
    str or None
        Compression type ("gz", "xz", "zip") or None for uncompressed.
    """
    name = str(path).lower()
    for comp_type, ext in SIGMF_COMPRESSED_EXTS.items():
        if name.endswith(ext):
            return comp_type
    return None


def _get_archive_basename(path):
    """Get the archive base name (without any sigmf archive extension).

    Parameters
    ----------
    path : Path
        Archive file path.

    Returns
    -------
    str
        Base name without sigmf extension.

    Examples
    --------
    >>> _get_archive_basename(Path("recording.sigmf"))
    'recording'
    >>> _get_archive_basename(Path("recording.sigmf.gz"))
    'recording'
    >>> _get_archive_basename(Path("my.recording.sigmf.zip"))
    'my.recording'
    """
    name = path.name
    # check compound extensions first (longest match)
    for ext in sorted(SIGMF_COMPRESSED_EXTS.values(), key=len, reverse=True):
        if name.endswith(ext):
            return name[: -len(ext)]
    if name.endswith(SIGMF_ARCHIVE_EXT):
        return name[: -len(SIGMF_ARCHIVE_EXT)]
    return path.stem


class SigMFArchive:
    """
    Archive a SigMFFile into a tar or zip file, optionally with compression.

    Parameters
    ----------

    sigmffile : SigMFFile
        A SigMFFile object with valid metadata and data_file.

    name : PathLike | str | bytes
        Path to archive file to create.
        If `name` doesn't end in a recognized sigmf archive extension,
        .sigmf will be appended. Recognized extensions:
        .sigmf, .sigmf.gz, .sigmf.xz, .sigmf.zip
        For example: if `name` == "/tmp/archive1", then the
        following archive will be created:
            /tmp/archive1.sigmf
            - archive1/
                - archive1.sigmf-meta
                - archive1.sigmf-data

    fileobj : BufferedWriter
        If `fileobj` is specified, it is used as an alternative to
        a file object opened in binary mode for `name`. It is
        supposed to be at position 0. `name` is not required, but
        if specified will be used to determine the directory and
        file names within the archive. `fileobj` won't be closed.
        For example: if `name` == "archive1" and fileobj is given,
        a tar archive will be written to fileobj with the
        following structure:
            - archive1/
                - archive1.sigmf-meta
                - archive1.sigmf-data

    compression : str, optional
        Compression type: "gz", "xz", "zip", or None (default).
        If None and `name` has a recognized compressed extension,
        compression is auto-detected from the extension.

    overwrite : bool, default False
        If False, raise exception if archive file already exists.

    Raises
    ------
    SigMFFileError
        If `sigmffile` has no data_file set, or if `name` is not writable,
        or if an invalid compression type is given.

    """

    VALID_COMPRESSIONS = {None, "gz", "xz", "zip"}

    def __init__(self, sigmffile, name=None, fileobj=None, compression=None, overwrite=False):
        is_buffer = fileobj is not None
        self.sigmffile = sigmffile
        self.path, arcname, fileobj, compression = self._resolve(name, fileobj, compression, overwrite)

        self._ensure_data_file_set()
        self._validate()

        # prepare temp files with metadata and data
        tmpdir = Path(tempfile.mkdtemp())
        meta_path = tmpdir / (arcname + SIGMF_METADATA_EXT)
        # for non-conforming datasets, keep the original file name so the
        # archive contents match the `core:dataset` reference in the metadata
        dataset_fn = self.sigmffile.get_global_field(keys.DATASET_KEY)
        is_ncd = dataset_fn is not None
        data_path = tmpdir / (dataset_fn if is_ncd else arcname + SIGMF_DATASET_EXT)

        with open(meta_path, "w") as handle:
            self.sigmffile.dump(handle)
        if isinstance(self.sigmffile.data_buffer, io.BytesIO):
            with open(data_path, "wb") as handle:
                handle.write(self.sigmffile.data_buffer.getbuffer())
        else:
            shutil.copy(self.sigmffile.data_file, data_path)

        if compression == "zip":
            self._write_zip(fileobj, arcname, tmpdir, meta_path, data_path)
        else:
            self._write_tar(fileobj, arcname, tmpdir, compression)

        if not is_buffer:
            # only close fileobj if we aren't working w/a buffer
            fileobj.close()
        shutil.rmtree(tmpdir)

    def _write_tar(self, fileobj, arcname, tmpdir, compression):
        """Write archive as tar (optionally compressed)."""
        mode = "w" if compression is None else f"w:{compression}"
        tar = tarfile.open(mode=mode, fileobj=fileobj, format=tarfile.PAX_FORMAT)
        tar.add(tmpdir, arcname=arcname, filter=self.chmod)
        tar.close()

    def _write_zip(self, fileobj, arcname, tmpdir, meta_path, data_path):
        """Write archive as zip."""
        with zipfile.ZipFile(fileobj, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            # add data file first (matches tar convention for faster metadata updates)
            zf.write(data_path, arcname=f"{arcname}/{data_path.name}")
            zf.write(meta_path, arcname=f"{arcname}/{arcname}{SIGMF_METADATA_EXT}")

    @staticmethod
    def chmod(tarinfo: tarfile.TarInfo):
        """permission filter for writing tar files"""
        if tarinfo.isdir():
            tarinfo.mode = 0o755  # dwrxw-rw-r
        else:
            tarinfo.mode = 0o644  # -wr-r--r--
        return tarinfo

    def _ensure_data_file_set(self):
        """Raise if the SigMFFile has no dataset to archive."""
        if self.sigmffile.data_file or isinstance(self.sigmffile.data_buffer, io.BytesIO):
            return
        if self.sigmffile.get_global_field(keys.METADATA_ONLY_KEY, False):
            raise SigMFFileError(
                "Cannot archive a metadata-only SigMF file because it has no dataset; "
                "write a `.sigmf-meta` file instead."
            )
        raise SigMFFileError("No data file in SigMFFile; use `set_data_file` before archiving.")

    def _validate(self):
        self.sigmffile.validate()

    def _resolve(self, name, fileobj, compression, overwrite=False, protected_paths=()):
        """
        Resolve both (name, fileobj) into (path, arcname, fileobj, compression) given either or both.

        Parameters
        ----------
        name : PathLike | str | bytes | None
            Path to archive file to create.
        fileobj : BufferedWriter | None
            Open file handle object.
        compression : str | None
            Compression type or None.
        overwrite : bool, default False
            If False, raise exception if archive file already exists.

        Returns
        -------
        path : Path
            Path of the archive file.
        arcname : str
            Name of the sigmf object within the archive.
        fileobj : BufferedWriter
            Open file handle object.
        compression : str | None
            Resolved compression type.
        """
        if compression not in self.VALID_COMPRESSIONS:
            raise SigMFFileError(f"Invalid compression type '{compression}'. Must be one of: {self.VALID_COMPRESSIONS}")

        if fileobj:
            try:
                fileobj.write(bytes())
                path = Path(fileobj.name)
                if not name:
                    arcname = _get_archive_basename(path)
                else:
                    arcname = name
            except io.UnsupportedOperation as exc:
                raise SigMFFileError(f"fileobj {fileobj} is not byte-writable.") from exc
            except AttributeError as exc:
                raise SigMFFileError(f"fileobj {fileobj} is invalid.") from exc
        elif name:
            path = Path(name)
            name_str = str(path).lower()

            # auto-detect compression from extension if not explicitly set
            detected = _detect_compression(path)
            if compression is None and detected is not None:
                compression = detected

            # check if path has a recognized archive extension
            has_archive_ext = any(name_str.endswith(ext) for ext in SIGMF_ARCHIVE_EXTS)

            if not has_archive_ext:
                if path.suffix == "":
                    # no extension — append the appropriate one
                    if compression is not None:
                        path = Path(str(path) + SIGMF_COMPRESSED_EXTS[compression])
                    else:
                        path = path.with_suffix(SIGMF_ARCHIVE_EXT)
                else:
                    # has an unrecognized extension
                    raise SigMFFileError(
                        f"Unrecognized archive extension for '{path.name}'. "
                        f"Recognized extensions: {sorted(SIGMF_ARCHIVE_EXTS)}"
                    )
            elif detected is not None and compression is not None and detected != compression:
                raise SigMFFileError(
                    f"Extension implies '{detected}' compression but compression='{compression}' was specified."
                )

            arcname = _get_archive_basename(path)

            if not overwrite and path.exists():
                raise SigMFFileExistsError(path, "Archive file")

            # Do not truncate any file supplying bytes to this archive.
            if path.exists() and any(path.samefile(source) for source in protected_paths if source.exists()):
                raise SigMFFileError(f"Cannot archive over a source file: {path}")

            try:
                fileobj = open(path, "wb")
            except (OSError, IOError) as exc:
                raise SigMFFileError(f"Can't open {name} for writing.") from exc
        else:
            raise SigMFFileError("Either `name` or `fileobj` needs to be defined.")

        return path, arcname, fileobj, compression


def _validate_member_name(member_name):
    """Reject archive member names that could escape the archive root."""
    path = PurePosixPath(member_name)
    if not member_name or path.is_absolute() or ".." in path.parts:
        raise SigMFFileError(f"Invalid SigMF archive member name: {member_name!r}")
    return path.as_posix()


class SigMFCollectionArchive(SigMFArchive):
    """
    Archive a SigMFCollection, with all of its Recordings, into a single file.

    The collection file is stored in the top-level directory of the archive
    and every Recording referenced by ``core:streams`` is stored alongside
    it, for example::

        collection.sigmf
        - collection.sigmf-collection
        - channel-0.sigmf-meta
        - channel-0.sigmf-data
        - channel-1.sigmf-meta
        - channel-1.sigmf-data

    Recording metadata and dataset files are written directly into the archive
    without copying through a temporary directory, so the SHA512 hashes in
    ``core:streams`` remain valid inside the archive. Non-conforming datasets
    referenced by ``core:dataset`` are included under their original filename,
    next to their metadata file. Collections loaded from an archive can also
    be re-archived without requiring the original source files on disk.

    Parameters
    ----------
    collection : SigMFCollection
        A collection whose streams exist below ``collection.base_path`` or
        were loaded from a SigMF archive.
    name : PathLike | str | bytes, optional
        Path to archive file to create. See `SigMFArchive` for the
        recognized extensions and compression handling.
    fileobj : BufferedWriter, optional
        Alternative writable binary file object. See `SigMFArchive`.
    compression : str, optional
        Compression type: "gz", "xz", "zip", or None (default).
    overwrite : bool, default False
        If False, raise exception if archive file already exists.

    Raises
    ------
    SigMFFileError
        If the collection is empty, a stream is duplicated, a referenced
        metadata or dataset file is missing, a stream hash does not match
        its metadata file, or a Recording is metadata-only.
    """

    def __init__(self, collection, name=None, fileobj=None, compression=None, overwrite=False):
        is_buffer = fileobj is not None
        self.collection = collection
        # validate everything before opening (and possibly truncating) the
        # output, so a bad collection cannot clobber an existing archive
        members = self._collect_members()
        protected = [
            source if isinstance(source, Path) else source[0]
            for source in members.values()
            if isinstance(source, (Path, tuple))
        ]
        self.path, arcname, fileobj, compression = self._resolve(
            name, fileobj, compression, overwrite, protected_paths=protected
        )

        try:
            # the collection file must live in the top-level directory
            if not arcname or Path(arcname).name != arcname:
                raise SigMFFileError(f"Invalid SigMF collection archive name: {arcname!r}")
            collection_member = _validate_member_name(arcname + SIGMF_COLLECTION_EXT)
            if collection_member in members:
                raise SigMFFileError(f"Collection file {collection_member!r} collides with a Recording file.")
            buf = io.StringIO()
            self.collection.dump(buf)
            buf.write("\n")
            collection_bytes = buf.getvalue().encode("utf-8")

            if compression == "zip":
                with zipfile.ZipFile(fileobj, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                    self._write_zip_member(zf, collection_member, collection_bytes)
                    for member_name, source in members.items():
                        self._write_zip_member(zf, member_name, source)
            else:
                mode = "w" if compression is None else f"w:{compression}"
                with tarfile.open(mode=mode, fileobj=fileobj, format=tarfile.PAX_FORMAT) as tar:
                    self._write_tar_member(tar, collection_member, collection_bytes)
                    for member_name, source in members.items():
                        self._write_tar_member(tar, member_name, source)
        finally:
            if not is_buffer:
                fileobj.close()

    def _write_tar_member(self, tar, member_name, source):
        """Write a file path, raw bytes, or (path, offset, size) slice directly into a tar archive."""
        if isinstance(source, Path):
            # Stream regular file contents, even when the loose dataset is a symlink.
            # The former staging copy also followed symlinks.
            info = tarfile.TarInfo(name=member_name)
            info.size = source.stat().st_size
            info.mode = 0o644
            with source.open("rb") as src:
                tar.addfile(info, src)
        elif isinstance(source, (bytes, bytearray, memoryview)):
            info = tarfile.TarInfo(name=member_name)
            info.size = len(source)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(source))
        else:
            src_path, offset, size = source
            info = tarfile.TarInfo(name=member_name)
            info.size = size
            info.mode = 0o644
            with open(src_path, "rb") as src:
                src.seek(offset)
                tar.addfile(info, src)

    @staticmethod
    def _write_zip_member(zf, member_name, source):
        """Write a file path, raw bytes, or (path, offset, size) slice directly into a zip archive."""
        if isinstance(source, Path):
            zf.write(source, arcname=member_name)
        elif isinstance(source, (bytes, bytearray, memoryview)):
            zf.writestr(member_name, source)
        else:
            src_path, offset, size = source
            with (
                zf.open(member_name, mode="w", force_zip64=size >= zipfile.ZIP64_LIMIT) as dst,
                open(src_path, "rb") as src,
            ):
                src.seek(offset)
                remaining = size
                while remaining > 0:
                    chunk = src.read(min(remaining, 1024 * 1024))
                    if not chunk:
                        raise SigMFFileError(f"Unexpected end of file while reading {src_path}")
                    dst.write(chunk)
                    remaining -= len(chunk)

    def _collect_members(self):
        """Validate the collection and map archive member names to source paths or archive data."""
        # local import to avoid a circular import at module load time
        from .hashing import calculate_sha512
        from .sigmffile import SigMFFile

        stream_names = self.collection.get_stream_names()
        if not stream_names:
            raise SigMFFileError("Cannot archive an empty SigMFCollection with no streams.")
        if len(set(stream_names)) != len(stream_names):
            raise SigMFFileError(f"SigMFCollection contains duplicate stream names: {stream_names}")
        self.collection.validate()

        archive_streams = getattr(self.collection, "_archive_streams", {})
        archive_meta_bytes = getattr(self.collection, "_archive_meta_bytes", {})
        archive_data_sources = getattr(self.collection, "_archive_data_sources", {})
        streams_by_name = {s.get("name"): s for s in self.collection.get_collection_field(keys.STREAMS_KEY, [])}

        # Verify hashes for disk-backed streams up front.
        if any(name not in archive_streams for name in stream_names):
            self.collection.verify_stream_hashes()

        base_path = Path(self.collection.base_path)
        members = {}
        for stream_name in stream_names:
            _validate_member_name(stream_name)
            meta_member = _validate_member_name(stream_name + SIGMF_METADATA_EXT)
            if stream_name in archive_streams:
                meta_bytes = archive_meta_bytes.get(stream_name)
                if meta_bytes is None:
                    raise SigMFFileError(f"Collection stream {stream_name!r} is missing archived metadata.")
                expected_hash = streams_by_name[stream_name].get("hash")
                if expected_hash and calculate_sha512(fileobj=io.BytesIO(meta_bytes)) != expected_hash:
                    raise SigMFFileError(f"Calculated file hash for {meta_member} does not match collection metadata.")
                metadata = json.loads(meta_bytes)
                meta_source = meta_bytes
            else:
                meta_path = base_path / meta_member
                if not meta_path.is_file():
                    raise SigMFFileError(f"Collection stream metadata file does not exist: {meta_path}")
                with open(meta_path, "rb") as handle:
                    metadata = json.load(handle)
                meta_source = meta_path

            # schema-validate each Recording exactly as single archiving does
            SigMFFile(metadata=metadata).validate()
            global_info = metadata.get(SigMFFile.GLOBAL_KEY, {})
            if global_info.get(keys.METADATA_ONLY_KEY, False):
                raise SigMFFileError(
                    f"Cannot archive metadata-only Recording {stream_name!r} because it has no dataset."
                )
            dataset_fn = global_info.get(keys.DATASET_KEY)
            if dataset_fn is None:
                data_member = _validate_member_name(stream_name + SIGMF_DATASET_EXT)
            else:
                if Path(dataset_fn).name != dataset_fn:
                    raise SigMFFileError(
                        f"core:dataset for stream {stream_name!r} must be a plain filename, got {dataset_fn!r}."
                    )
                parent = PurePosixPath(stream_name).parent
                data_member = _validate_member_name((parent / dataset_fn).as_posix())

            if stream_name in archive_streams:
                if stream_name in archive_data_sources:
                    data_source = archive_data_sources[stream_name]
                else:
                    sigmffile = archive_streams[stream_name]
                    if sigmffile.data_buffer is not None:
                        data_source = sigmffile.data_buffer.getbuffer()
                    elif sigmffile.data_file is not None and Path(sigmffile.data_file).is_file():
                        data_source = Path(sigmffile.data_file)
                    else:
                        raise SigMFFileError(f"Collection stream {stream_name!r} has no archived dataset.")
            else:
                data_path = base_path / data_member
                if not data_path.is_file():
                    raise SigMFFileError(f"Collection stream dataset file does not exist: {data_path}")
                data_source = data_path

            for member_name, source in ((meta_member, meta_source), (data_member, data_source)):
                if member_name in members:
                    raise SigMFFileError(f"Duplicate file in SigMFCollection archive: {member_name!r}")
                members[member_name] = source
        return members

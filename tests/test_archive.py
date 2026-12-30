# Copyright: Multiple Authors
#
# This file is part of sigmf-python. https://github.com/sigmf/sigmf-python
#
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Tests for SigMFArchive"""

import codecs
import json
import shutil
import tarfile
import tempfile
import unittest
from pathlib import Path

import jsonschema
import numpy as np

from sigmf import DATATYPE_KEY, SigMFCollection, SigMFFile, error, fromfile
from sigmf.archivereader import SigMFArchiveReader

from .conftest import TEST_FLOAT32_DATA, TEST_METADATA


class TestSigMFArchive(unittest.TestCase):
    """Tests for SigMF Archive functionality"""

    def setUp(self):
        """Create temporary directory and test SigMFFile"""
        self.temp_dir = Path(tempfile.mkdtemp())
        self.temp_path_data = self.temp_dir / "trash.sigmf-data"
        self.temp_path_meta = self.temp_dir / "trash.sigmf-meta"
        self.temp_path_archive = self.temp_dir / "test.sigmf"
        TEST_FLOAT32_DATA.tofile(self.temp_path_data)
        self.sigmf_object = SigMFFile(TEST_METADATA, data_file=self.temp_path_data)
        self.sigmf_object.tofile(self.temp_path_meta)
        self.sigmf_object.tofile(self.temp_path_archive)
        self.sigmf_tarfile = tarfile.open(self.temp_path_archive, mode="r", format=tarfile.PAX_FORMAT)

    def tearDown(self):
        """Clean up temporary directory"""
        shutil.rmtree(self.temp_dir)

    def test_archive_creation_requires_data_file(self):
        """Test that archiving without data file raises error"""
        self.sigmf_object.data_file = None
        with self.assertRaises(error.SigMFFileError):
            self.sigmf_object.archive(name=self.temp_path_archive, overwrite=True)

    def test_archive_metadata_only_raises(self):
        """Test that archiving a metadata-only file raises a descriptive error"""
        meta = SigMFFile()
        meta.set_global_field(DATATYPE_KEY, "rf32_le")
        meta.set_global_field("core:metadata_only", True)
        meta.add_capture(0)
        with self.assertRaises(error.SigMFFileError) as context:
            meta.tofile(self.temp_dir / "meta_only.sigmf")
        self.assertIn("metadata-only", str(context.exception))

    def test_archive_creation_validates_metadata(self):
        """Test that invalid metadata raises error"""
        del self.sigmf_object._metadata["global"]["core:datatype"]  # required field
        with self.assertRaises(jsonschema.exceptions.ValidationError):
            self.sigmf_object.archive(name=self.temp_path_archive, overwrite=True)

    def test_archive_creation_validates_extension(self):
        """Test that wrong extension raises error"""
        wrong_name = self.temp_dir / "temp_archive.zip"
        with self.assertRaises(error.SigMFFileError):
            self.sigmf_object.archive(name=wrong_name)

    def test_fileobj_ignores_extension(self):
        """Test that file object extension is ignored"""
        temp_archive_tar = self.temp_dir / "test.sigmf.tar"
        with open(temp_archive_tar, "wb") as temp:
            self.sigmf_object.archive(fileobj=temp)

    def test_custom_name_overrides_fileobj_name(self):
        """Test that name is used in file object"""
        with open(self.temp_path_archive, "w+b") as temp:
            self.sigmf_object.archive(name="testarchive", fileobj=temp)
            temp.seek(0)  # rewind to beginning of file after writing
            sigmf_tarfile = tarfile.open(fileobj=temp, mode="r")
            basedir, file1, file2 = sigmf_tarfile.getmembers()
            self.assertEqual(basedir.name, "testarchive")
            self.assertEqual(Path(file1.name).stem, "testarchive")
            self.assertEqual(Path(file2.name).stem, "testarchive")

    def test_fileobj_remains_open_after_archive(self):
        """Test that file object is not closed after archiving"""
        with open(self.temp_path_archive, "wb") as temp:
            self.sigmf_object.archive(fileobj=temp)
            self.assertFalse(temp.closed)

    def test_readonly_fileobj_raises_error(self):
        """Test that unwritable file object raises error"""
        temp_path = self.temp_dir / "temp_archive.sigmf"
        temp_path.touch()
        with open(temp_path, "rb") as temp:
            with self.assertRaises(error.SigMFFileError):
                self.sigmf_object.archive(fileobj=temp)

    def test_invalid_path_raises_error(self):
        """Test that unwritable name raises error"""
        # Cannot assume /root/ is unwritable (e.g. Docker environment)
        # so use invalid filename
        unwritable_file = "/bad_name/"
        with self.assertRaises(error.SigMFFileError):
            self.sigmf_object.archive(name=unwritable_file)

    def test_archive_contains_directory_and_files(self):
        """Test archive layout structure"""
        basedir, file1, file2 = self.sigmf_tarfile.getmembers()
        self.assertTrue(tarfile.TarInfo.isdir(basedir))
        self.assertTrue(tarfile.TarInfo.isfile(file1))
        self.assertTrue(tarfile.TarInfo.isfile(file2))

    def test_archive_files_have_correct_names_and_extensions(self):
        """Test tarfile names and extensions"""
        basedir, file1, file2 = self.sigmf_tarfile.getmembers()
        archive_name = basedir.name
        self.assertEqual(archive_name, Path(self.temp_path_archive).stem)
        file_extensions = {".sigmf-data", ".sigmf-meta"}

        file1_name, file1_ext = Path(file1.name).stem, Path(file1.name).suffix
        self.assertEqual(file1_name, archive_name)
        self.assertIn(file1_ext, file_extensions)

        file_extensions.remove(file1_ext)

        file2_name, file2_ext = Path(file2.name).stem, Path(file2.name).suffix
        self.assertEqual(file2_name, archive_name)
        self.assertIn(file2_ext, file_extensions)

    def test_archive_files_have_correct_permissions(self):
        """Test tarfile permissions"""
        basedir, file1, file2 = self.sigmf_tarfile.getmembers()
        self.assertEqual(basedir.mode, 0o755)
        self.assertEqual(file1.mode, 0o644)
        self.assertEqual(file2.mode, 0o644)

    def test_archive_contents_match_original_data(self):
        """Test archive contents"""
        _, file1, file2 = self.sigmf_tarfile.getmembers()
        if file1.name.endswith(".sigmf-meta"):
            mdfile = file1
            datfile = file2
        else:
            mdfile = file2
            datfile = file1

        bytestream_reader = codecs.getreader("utf-8")  # bytes -> str
        mdfile_reader = bytestream_reader(self.sigmf_tarfile.extractfile(mdfile))
        self.assertEqual(json.load(mdfile_reader), TEST_METADATA)

        datfile_reader = self.sigmf_tarfile.extractfile(datfile)
        # calling `fileno` on `tarfile.ExFileObject` throws error (?), but
        # np.fromfile requires it, so we need this extra step
        data = np.frombuffer(datfile_reader.read(), dtype=np.float32)

        np.testing.assert_array_equal(data, TEST_FLOAT32_DATA)

    def test_tarfile_format(self):
        """Tar file format is PAX"""
        self.assertEqual(self.sigmf_tarfile.format, tarfile.PAX_FORMAT)

    def test_archive_read_samples(self):
        """test that read_samples works correctly with archived data"""
        # load from archive
        archive_mdfile = fromfile(self.temp_path_archive)

        # verify sample count matches
        expected_sample_count = len(self.sigmf_object)
        self.assertEqual(archive_mdfile.sample_count, expected_sample_count)

        # verify read_samples returns same as slice
        samples_orig = TEST_FLOAT32_DATA[3:13]
        samples_read = archive_mdfile.read_samples(start_index=3, count=10)
        samples_sliced = archive_mdfile[3:13]
        np.testing.assert_array_equal(samples_orig, samples_sliced)
        np.testing.assert_array_equal(samples_orig, samples_read)

    def test_archive_read_samples_beyond_end(self):
        """test that read_samples beyond end of data raises error"""
        meta = fromfile(self.temp_path_archive)
        # FIXME: Should this raise a SigMFFileError instead?
        with self.assertRaises(OSError):
            meta.read_samples(start_index=meta.sample_count + 10, count=5)


class TestCompressedArchive(unittest.TestCase):
    """Tests for compressed SigMF archive support."""

    def setUp(self):
        """create test data and sigmf object"""
        self.temp_dir = Path(tempfile.mkdtemp())
        self.temp_path_data = self.temp_dir / "test.sigmf-data"
        TEST_FLOAT32_DATA.tofile(self.temp_path_data)
        self.sigmf_object = SigMFFile(TEST_METADATA, data_file=self.temp_path_data)
        self.original_samples = self.sigmf_object.read_samples()

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_roundtrip_all_formats(self):
        """compressed archives roundtrip with data intact"""
        for ext in ["sigmf.gz", "sigmf.xz", "sigmf.zip"]:
            path = self.temp_dir / f"test.{ext}"
            self.sigmf_object.archive(name=path, overwrite=True)
            self.assertTrue(path.exists())
            loopback = fromfile(path)
            np.testing.assert_array_equal(self.original_samples, loopback[:])
            # verify metadata preserved
            self.assertEqual(
                self.sigmf_object.get_global_field(DATATYPE_KEY),
                loopback.get_global_field(DATATYPE_KEY),
            )

    def test_compressed_smaller_than_uncompressed(self):
        """compressed archives are smaller than uncompressed"""
        paths = {
            "sigmf": self.temp_dir / "test.sigmf",
            "gz": self.temp_dir / "test.sigmf.gz",
            "xz": self.temp_dir / "test.sigmf.xz",
            "zip": self.temp_dir / "test.sigmf.zip",
        }
        for path in paths.values():
            self.sigmf_object.archive(name=path, overwrite=True)

        uncompressed_size = paths["sigmf"].stat().st_size
        for key in ["gz", "xz", "zip"]:
            self.assertLess(paths[key].stat().st_size, uncompressed_size)

    def test_explicit_compression_param(self):
        """explicit compression parameter adds correct extension"""
        path = self.temp_dir / "foo"
        self.sigmf_object.archive(name=path, compression="gz", overwrite=True)
        expected = self.temp_dir / "foo.sigmf.gz"
        self.assertTrue(expected.exists())
        loopback = fromfile(expected)
        np.testing.assert_array_equal(self.original_samples, loopback[:])

    def test_invalid_compression_raises_error(self):
        """invalid compression type raises error"""
        path = self.temp_dir / "bad.sigmf"
        for unsupported in ["bz2", "7z"]:
            with self.assertRaises(error.SigMFFileError):
                self.sigmf_object.archive(name=path, compression=unsupported, overwrite=True)

    def test_mismatched_extension_and_compression_raises_error(self):
        """mismatched extension and compression parameter raises error"""
        path = self.temp_dir / "foo.sigmf.gz"
        with self.assertRaises(error.SigMFFileError):
            self.sigmf_object.archive(name=path, compression="xz", overwrite=True)
        with self.assertRaises(error.SigMFFileError):
            self.sigmf_object.tofile(path, compression="xz", overwrite=True)

    def test_uncompressed_archive_uses_memmap(self):
        """uncompressed archives use memmap for data access"""
        path = self.temp_dir / "foo.sigmf"
        self.sigmf_object.archive(name=path, overwrite=True)
        reader = SigMFArchiveReader(path)
        self.assertIsInstance(reader.sigmffile._memmap, np.memmap)

    def test_tofile_sigmf_ext(self):
        """tofile() with .sigmf extension creates archive"""
        path = self.temp_dir / "foo.sigmf"
        self.sigmf_object.tofile(path, overwrite=True)
        self.assertTrue(path.exists())
        self.assertFalse((self.temp_dir / "foo.sigmf-meta").exists())
        loopback = fromfile(path)
        np.testing.assert_array_equal(self.original_samples, loopback[:])

    def test_tofile_compressed_ext(self):
        """tofile() with compressed extensions creates compressed archives"""
        for ext, name in [("gz", "bar"), ("xz", "baz"), ("zip", "qux")]:
            path = self.temp_dir / f"{name}.sigmf.{ext}"
            self.sigmf_object.tofile(path, overwrite=True)
            self.assertTrue(path.exists())
            self.assertFalse((self.temp_dir / f"{name}.sigmf.{ext}.sigmf-meta").exists())
            loopback = fromfile(path)
            np.testing.assert_array_equal(self.original_samples, loopback[:])

    def test_tofile_explicit_compression(self):
        """tofile() with explicit compression parameter adds correct extension"""
        path = self.temp_dir / "foo"
        self.sigmf_object.tofile(path, compression="xz", overwrite=True)
        expected = self.temp_dir / "foo.sigmf.xz"
        self.assertTrue(expected.exists())
        self.assertFalse((self.temp_dir / "foo.sigmf").exists())
        loopback = fromfile(expected)
        np.testing.assert_array_equal(self.original_samples, loopback[:])

    def test_archive_sigmf_ext(self):
        """archive() with .sigmf extension creates archive"""
        path = self.temp_dir / "bar.sigmf"
        self.sigmf_object.archive(name=path, overwrite=True)
        self.assertTrue(path.exists())
        loopback = fromfile(path)
        np.testing.assert_array_equal(self.original_samples, loopback[:])

    def test_archive_compressed_ext(self):
        """archive() with compressed extensions creates compressed archives"""
        for ext, name in [("gz", "foo"), ("xz", "bar"), ("zip", "baz")]:
            path = self.temp_dir / f"{name}.sigmf.{ext}"
            self.sigmf_object.archive(name=path, overwrite=True)
            self.assertTrue(path.exists())
            loopback = fromfile(path)
            np.testing.assert_array_equal(self.original_samples, loopback[:])

    def test_archive_explicit_compression(self):
        """archive() with explicit compression parameter adds correct extension"""
        path = self.temp_dir / "qux"
        self.sigmf_object.archive(name=path, compression="xz", overwrite=True)
        expected = self.temp_dir / "qux.sigmf.xz"
        self.assertTrue(expected.exists())
        loopback = fromfile(expected)
        np.testing.assert_array_equal(self.original_samples, loopback[:])

    def test_data_buffer_writes_data_file(self):
        """tofile() with data_buffer writes both metadata and data files"""
        # create sigmffile with data_buffer (like sigmf.fromarray does)
        import io

        data_buffer = io.BytesIO()
        data_buffer.write(TEST_FLOAT32_DATA.tobytes())
        data_buffer.seek(0)

        meta = SigMFFile(TEST_METADATA)
        meta.set_data_file(data_buffer=data_buffer)

        # tofile without archive extension should create separate files
        path = self.temp_dir / "generated"
        meta.tofile(path, overwrite=True)

        # should create both .sigmf-meta and .sigmf-data
        expected_meta = self.temp_dir / "generated.sigmf-meta"
        expected_data = self.temp_dir / "generated.sigmf-data"
        self.assertTrue(expected_meta.exists())
        self.assertTrue(expected_data.exists())

        # verify data roundtrips correctly
        loopback = fromfile(path)
        np.testing.assert_array_equal(TEST_FLOAT32_DATA, loopback[:])


class TestCollectionArchive(unittest.TestCase):
    """Tests for archiving a SigMFCollection with multiple Recordings"""

    def setUp(self):
        """Create two Recordings with distinct data and a collection of them"""
        self.temp_dir = Path(tempfile.mkdtemp())
        self.data = {
            "channel-0": TEST_FLOAT32_DATA,
            "channel-1": TEST_FLOAT32_DATA + 100,
        }
        for name, samples in self.data.items():
            samples.tofile(self.temp_dir / f"{name}.sigmf-data")
            metadata = json.loads(json.dumps(TEST_METADATA))
            del metadata["global"]["core:sha512"]  # recomputed for each dataset
            meta = SigMFFile(metadata, data_file=self.temp_dir / f"{name}.sigmf-data")
            meta.tofile(self.temp_dir / f"{name}.sigmf-meta", overwrite=True)
        self.collection = SigMFCollection(
            metafiles=[f"{name}.sigmf-meta" for name in self.data],
            base_path=str(self.temp_dir),
        )

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def assert_collection_roundtrip(self, archive_path):
        """fromfile() on a collection archive returns every Recording intact"""
        loopback = fromfile(archive_path)
        self.assertIsInstance(loopback, SigMFCollection)
        self.assertEqual(len(loopback), 2)
        self.assertEqual(loopback.get_stream_names(), list(self.data))
        for index, (name, samples) in enumerate(self.data.items()):
            by_index = loopback.get_SigMFFile(stream_index=index)
            by_name = loopback.get_SigMFFile(stream_name=name)
            np.testing.assert_array_equal(samples, by_index.read_samples())
            np.testing.assert_array_equal(samples, by_name[:])
        return loopback

    def test_collection_archive_roundtrip(self):
        """archive() stores the collection and both Recordings in one file"""
        archive_path = self.temp_dir / "collection.sigmf"
        self.assertEqual(self.collection.archive(name=archive_path), archive_path)
        with tarfile.open(archive_path, mode="r") as tar:
            self.assertEqual(
                sorted(tar.getnames()),
                [
                    "channel-0.sigmf-data",
                    "channel-0.sigmf-meta",
                    "channel-1.sigmf-data",
                    "channel-1.sigmf-meta",
                    "collection.sigmf-collection",
                ],
            )
        self.assert_collection_roundtrip(archive_path)

    def test_collection_archive_compressed_roundtrip(self):
        """compressed collection archives roundtrip in every format"""
        for ext in ["sigmf.gz", "sigmf.xz", "sigmf.zip"]:
            archive_path = self.temp_dir / f"collection.{ext}"
            self.collection.archive(name=archive_path, overwrite=True)
            self.assert_collection_roundtrip(archive_path)

    def test_collection_tofile_archive_extensions(self):
        """tofile() creates an archive for archive extensions, a file otherwise"""
        archive_path = self.temp_dir / "via-tofile.sigmf"
        self.collection.tofile(archive_path, overwrite=True)
        self.assert_collection_roundtrip(archive_path)

        compressed_path = self.temp_dir / "via-tofile.sigmf.gz"
        self.collection.tofile(compressed_path, overwrite=True)
        self.assert_collection_roundtrip(compressed_path)

        collection_path = self.temp_dir / "plain.sigmf-collection"
        self.collection.tofile(collection_path, overwrite=True)
        self.assertTrue(collection_path.exists())
        self.assertIsInstance(fromfile(collection_path), SigMFCollection)

    def test_collection_archive_fileobj(self):
        """archive() can write a collection archive to a file object"""
        archive_path = self.temp_dir / "buffered.sigmf"
        with open(archive_path, "wb") as handle:
            self.collection.archive(name="buffered", fileobj=handle)
            self.assertFalse(handle.closed)
        self.assert_collection_roundtrip(archive_path)

    def test_collection_archive_overwrite_protection(self):
        """archive() refuses to overwrite an existing archive by default"""
        archive_path = self.temp_dir / "collection.sigmf"
        self.collection.archive(name=archive_path)
        with self.assertRaises(error.SigMFFileExistsError):
            self.collection.archive(name=archive_path)

    def test_empty_collection_archive_raises(self):
        """archiving a collection without streams raises an error"""
        with self.assertRaises(error.SigMFFileError):
            SigMFCollection().archive(name=self.temp_dir / "empty.sigmf")

    def test_missing_dataset_archive_raises(self):
        """archiving fails when a stream dataset is missing"""
        (self.temp_dir / "channel-1.sigmf-data").unlink()
        with self.assertRaises(error.SigMFFileError):
            self.collection.archive(name=self.temp_dir / "broken.sigmf")

    def test_stream_hash_mismatch_archive_raises(self):
        """archiving fails when a metadata file changed after collection creation"""
        meta_path = self.temp_dir / "channel-0.sigmf-meta"
        metadata = json.loads(meta_path.read_text())
        metadata["global"]["core:description"] = "changed after the fact"
        meta_path.write_text(json.dumps(metadata))
        with self.assertRaises(error.SigMFFileError):
            self.collection.archive(name=self.temp_dir / "stale.sigmf")

    def test_multiple_recordings_without_collection_rejected(self):
        """reading a multi-Recording archive without a collection is an error"""
        archive_path = self.temp_dir / "orphans.sigmf"
        with tarfile.open(archive_path, mode="w") as tar:
            for name in self.data:
                tar.add(self.temp_dir / f"{name}.sigmf-meta", arcname=f"{name}.sigmf-meta")
                tar.add(self.temp_dir / f"{name}.sigmf-data", arcname=f"{name}.sigmf-data")
        with self.assertRaises(error.SigMFFileError):
            fromfile(archive_path)

    def test_collection_archive_no_temp_dir(self):
        """archive() writes collection members directly without a temporary directory"""
        from unittest import mock

        for ext in ["sigmf", "sigmf.zip"]:
            archive_path = self.temp_dir / f"direct.{ext}"
            with (
                mock.patch("sigmf.archive.tempfile.mkdtemp") as mock_mkdtemp,
                mock.patch("sigmf.archive.shutil.copy") as mock_copy,
            ):
                self.collection.archive(name=archive_path, overwrite=True)
                mock_mkdtemp.assert_not_called()
                mock_copy.assert_not_called()
            self.assert_collection_roundtrip(archive_path)

    def test_uncompressed_collection_archive_uses_memmap(self):
        """uncompressed collection archives use memmap for each Recording"""
        archive_path = self.temp_dir / "memmap.sigmf"
        self.collection.archive(name=archive_path)
        reader = SigMFArchiveReader(archive_path)
        self.assertEqual(len(reader.sigmffiles), 2)
        for sigmffile, expected in zip(reader.sigmffiles, self.data.values()):
            self.assertIsInstance(sigmffile._memmap, np.memmap)
            np.testing.assert_array_equal(expected, sigmffile[:])

    def test_collection_archive_reader_sequence_protocol(self):
        """__len__, __iter__, and __getitem__ operate on SigMFFile list for collections"""
        archive_path = self.temp_dir / "collection.sigmf"
        self.collection.archive(name=archive_path)
        reader = SigMFArchiveReader(archive_path)

        self.assertEqual(len(reader), 2)
        items = list(reader)
        self.assertEqual(len(items), 2)
        for idx, (expected_name, expected_samples) in enumerate(self.data.items()):
            self.assertIsInstance(reader[idx], SigMFFile)
            self.assertIs(reader[idx], items[idx])
            self.assertIs(reader[idx], reader.collection.get_SigMFFile(stream_name=expected_name))
            np.testing.assert_array_equal(expected_samples, reader[idx][:])
        self.assertEqual(reader[:], items)
        public = fromfile(archive_path)
        public_items = list(public)
        self.assertEqual(len(public), 2)
        self.assertEqual(public[:], public_items)
        self.assertIs(public[0], public_items[0])
        self.assertIs(public[-1], public_items[-1])
        with self.assertRaises(IndexError):
            _ = public[2]

        # single recording archive keeps sample-level behavior
        single_archive = self.temp_dir / "single.sigmf"
        self.collection.get_SigMFFile(stream_index=0).archive(name=single_archive)
        single_reader = SigMFArchiveReader(single_archive)
        expected_single = self.data["channel-0"]
        self.assertEqual(len(single_reader), len(expected_single))
        np.testing.assert_array_equal(expected_single, np.concatenate(list(single_reader)))
        np.testing.assert_array_equal(expected_single[2:6], single_reader[2:6])

    def test_collection_rearchive_without_original_files(self):
        """a collection loaded from an archive can be re-archived after originals are deleted"""
        source_archive = self.temp_dir / "example.sigmf"
        self.collection.archive(name=source_archive)
        for name in self.data:
            (self.temp_dir / f"{name}.sigmf-meta").unlink()
            (self.temp_dir / f"{name}.sigmf-data").unlink()

        loaded = fromfile(source_archive)
        for ext in ["sigmf.gz", "sigmf.xz", "sigmf.zip", "sigmf"]:
            target = self.temp_dir / f"rearchived.{ext}"
            loaded.archive(name=target, overwrite=True)
            self.assert_collection_roundtrip(target)

        # also verify re-archiving from a compressed archive back to uncompressed
        from_gz = fromfile(self.temp_dir / "rearchived.sigmf.gz")
        from_gz_target = self.temp_dir / "from_gz.sigmf"
        from_gz.archive(name=from_gz_target, overwrite=True)
        self.assert_collection_roundtrip(from_gz_target)

    def test_collection_archive_rejects_overwrite_of_source(self):
        """Rearchiving must not truncate the source while its recordings are mapped."""
        source = self.temp_dir / "source.sigmf"
        self.collection.archive(source)
        expected = source.read_bytes()
        loaded = fromfile(source)
        with self.assertRaises(error.SigMFFileError):
            loaded.archive(source, overwrite=True)
        self.assertEqual(source.read_bytes(), expected)
        self.assert_collection_roundtrip(source)

    def test_collection_archive_streams_symlink_contents(self):
        """Direct writing preserves the former staging copy's symlink behavior."""
        dataset = self.temp_dir / "channel-0.sigmf-data"
        target = self.temp_dir / "actual.raw"
        dataset.rename(target)
        try:
            dataset.symlink_to(target)
        except OSError:
            self.skipTest("Symlinks unavailable")
        archive = self.temp_dir / "symlink.sigmf"
        self.collection.archive(archive)
        with tarfile.open(archive) as tar:
            self.assertTrue(tar.getmember(dataset.name).isfile())
        self.assert_collection_roundtrip(archive)

    def test_collection_ncd_preserves_sample_bounds_and_raw_bytes(self):
        """Memmap sample bounds exclude NCD header/trailer, but rearchiving includes them."""
        import sigmf

        samples = self.data["channel-0"]
        data = self.temp_dir / "raw.bin"
        header, trailer = b"header!", b"trailer!"
        original = header + samples.tobytes() + trailer
        data.write_bytes(original)
        meta = SigMFFile(global_info={
            sigmf.DATATYPE_KEY: "rf32_le",
            sigmf.NUM_CHANNELS_KEY: 1,
            sigmf.TRAILING_BYTES_KEY: len(trailer),
            sigmf.DATASET_KEY: data.name,
        })
        meta.add_capture(0, metadata={sigmf.HEADER_BYTES_KEY: len(header)})
        meta.set_data_file(data_file=data, offset=len(header))
        meta.tofile(self.temp_dir / "raw.sigmf-meta")
        collection = SigMFCollection(
            metafiles=["raw.sigmf-meta", "channel-1.sigmf-meta"], base_path=self.temp_dir
        )
        src = self.temp_dir / "ncd.sigmf"
        collection.archive(src)
        meta = None
        data.unlink()
        (self.temp_dir / "raw.sigmf-meta").unlink()
        with tarfile.open(src) as tar:
            offset = tar.getmember("raw.bin").offset_data
        loaded = fromfile(src)
        stream = loaded[0]
        self.assertIsInstance(stream._memmap, np.memmap)
        self.assertEqual(stream._memmap.offset, offset + len(header))
        self.assertEqual(stream._memmap.nbytes, samples.nbytes)
        np.testing.assert_array_equal(stream[:], samples)
        dst = self.temp_dir / "ncd.sigmf.gz"
        loaded.archive(dst)
        with tarfile.open(dst) as tar:
            self.assertEqual(tar.extractfile("raw.bin").read(), original)
        np.testing.assert_array_equal(fromfile(dst)[0][:], samples)

    def test_collection_rearchive_zip64_slice(self):
        """A streamed member above the Zip64 limit must select Zip64 before writing."""
        import zipfile
        from unittest import mock

        src = self.temp_dir / "zip64.sigmf"
        self.collection.archive(src)
        loaded = fromfile(src)
        dst = self.temp_dir / "zip64.sigmf.zip"
        # Reduce the limit rather than allocating a multi-gigabyte fixture.
        with mock.patch("zipfile.ZIP64_LIMIT", 64):
            loaded.archive(dst)
        with zipfile.ZipFile(dst) as archive:
            self.assertEqual(archive.read("channel-0.sigmf-data"), self.data["channel-0"].tobytes())
        self.assert_collection_roundtrip(dst)

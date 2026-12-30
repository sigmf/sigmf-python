# Copyright: Multiple Authors
#
# This file is part of sigmf-python. https://github.com/sigmf/sigmf-python
#
# SPDX-License-Identifier: LGPL-3.0-or-later

"""SigMFFile Object"""

import codecs
import copy
import io
import json
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np

from . import __specification__, hashing, keys, schema, validate
from .archive import (
    SigMFArchive,
    SigMFCollectionArchive,
    _detect_compression,
)
from .error import (
    SigMFAccessError,
    SigMFConversionError,
    SigMFError,
    SigMFFileError,
    SigMFFileExistsError,
)
from .keys import (
    SIGMF_ARCHIVE_EXT,
    SIGMF_COLLECTION_EXT,
    SIGMF_COMPRESSED_EXTS,
    SIGMF_DATASET_EXT,
    SIGMF_METADATA_EXT,
)
from .utils import dict_merge, get_data_type_str


class _DeprecatingKey:
    """Descriptor that emits DeprecationWarning when a field key constant is
    accessed from the class or an instance, directing users to the sigmf module level.
    Each attribute name only warns once per interpreter session."""

    _warned: set = set()

    def __init__(self, value):
        self._value = value
        self._attr_name = None

    def __set_name__(self, owner, name):
        self._attr_name = name

    def __get__(self, obj, objtype=None):
        if self._attr_name not in _DeprecatingKey._warned:
            _DeprecatingKey._warned.add(self._attr_name)
            cls_name = (objtype or type(obj)).__name__
            warnings.warn(
                f"{cls_name}.{self._attr_name} is deprecated and will be removed in a future version, "
                f"use sigmf.{self._attr_name}",
                DeprecationWarning,
                stacklevel=2,
            )
        return self._value


class _SigMFDeprecatingMeta(type):
    """Metaclass that emits DeprecationWarning for renamed key constants."""

    _warned: set = set()

    def __getattr__(cls, name):
        if name in keys._DEPRECATED_ALIASES:
            new_name, value = keys._DEPRECATED_ALIASES[name]
            if name not in _SigMFDeprecatingMeta._warned:
                _SigMFDeprecatingMeta._warned.add(name)
                warnings.warn(
                    f"{cls.__name__}.{name} is deprecated and will be removed in a future version, "
                    f"use sigmf.{new_name} or {cls.__name__}.{new_name}",
                    DeprecationWarning,
                    stacklevel=2,
                )
            return value
        raise AttributeError(f"type object '{cls.__name__}' has no attribute '{name}'")


class SigMFMetafile(metaclass=_SigMFDeprecatingMeta):
    VALID_KEYS: dict[str, list[str]] = {}

    def __init__(self):
        self.schema = None
        self.shape = None
        self._metadata = None
        self._declared_version = None

    def __str__(self):
        return self.dumps()

    def __repr__(self):
        return f"SigMFFile({self})"

    def __iter__(self):
        """special method to iterate through samples"""
        self.iter_position = 0
        return self

    def ordered_metadata(self):
        """
        Get a nicer representation of _metadata. Will sort keys, but put the
        top-level fields 'global', 'captures', 'annotations' in front.

        Returns
        -------
        ordered_meta : OrderedDict
            Cleaner representation of _metadata with top-level keys correctly
            ordered and the rest of the keys sorted.
        """
        ordered_meta = OrderedDict()
        for top_key in self.VALID_KEYS.keys():
            if top_key not in self._metadata:
                raise SigMFAccessError("key '{}' is not a VALID KEY for metadata".format(top_key))
            ordered_meta[top_key] = json.loads(json.dumps(self._metadata[top_key], sort_keys=True))
        # If there are other top-level keys, they go later
        # TODO: sort potential `other` top-level keys
        for oth_key, oth_val in self._metadata.items():
            if oth_key not in self.VALID_KEYS.keys():
                ordered_meta[oth_key] = json.loads(json.dumps(oth_val, sort_keys=True))
        return ordered_meta

    def dump(self, filep, pretty=True):
        """
        Write metadata to a file.

        Parameters
        ----------
        filep : object
            File pointer or something that json.dump() can handle.
        pretty : bool, default True
            When True will write more human-readable output, otherwise will be flat JSON.
        """
        json.dump(
            self.ordered_metadata(),
            filep,
            indent=4 if pretty else None,
            separators=(",", ": ") if pretty else None,
        )

    def dumps(self, pretty=True):
        """
        Get a string representation of the metadata.

        Parameters
        ----------
        pretty : bool, default True
            When True will write more human-readable output, otherwise will be flat JSON.

        Returns
        -------
        string
            String representation of the metadata using json formatter.
        """
        return json.dumps(
            self.ordered_metadata(),
            indent=4 if pretty else None,
            separators=(",", ": ") if pretty else None,
        )


class SigMFFile(SigMFMetafile):
    # field key constants — access via sigmf.XYZ_KEY; class-level access is deprecated
    SAMPLE_START_KEY = _DeprecatingKey(keys.SAMPLE_START_KEY)
    SAMPLE_COUNT_KEY = _DeprecatingKey(keys.SAMPLE_COUNT_KEY)
    GLOBAL_INDEX_KEY = _DeprecatingKey(keys.GLOBAL_INDEX_KEY)
    OFFSET_KEY = _DeprecatingKey(keys.OFFSET_KEY)
    NUM_CHANNELS_KEY = _DeprecatingKey(keys.NUM_CHANNELS_KEY)
    SHA512_KEY = _DeprecatingKey(keys.SHA512_KEY)
    VERSION_KEY = _DeprecatingKey(keys.VERSION_KEY)
    DATATYPE_KEY = _DeprecatingKey(keys.DATATYPE_KEY)
    FREQUENCY_KEY = _DeprecatingKey(keys.FREQUENCY_KEY)
    HEADER_BYTES_KEY = _DeprecatingKey(keys.HEADER_BYTES_KEY)
    FREQ_LOWER_EDGE_KEY = _DeprecatingKey(keys.FREQ_LOWER_EDGE_KEY)
    FREQ_UPPER_EDGE_KEY = _DeprecatingKey(keys.FREQ_UPPER_EDGE_KEY)
    SAMPLE_RATE_KEY = _DeprecatingKey(keys.SAMPLE_RATE_KEY)
    COMMENT_KEY = _DeprecatingKey(keys.COMMENT_KEY)
    DESCRIPTION_KEY = _DeprecatingKey(keys.DESCRIPTION_KEY)
    AUTHOR_KEY = _DeprecatingKey(keys.AUTHOR_KEY)
    META_DOI_KEY = _DeprecatingKey(keys.META_DOI_KEY)
    DATA_DOI_KEY = _DeprecatingKey(keys.DATA_DOI_KEY)
    GENERATOR_KEY = _DeprecatingKey(keys.GENERATOR_KEY)
    LABEL_KEY = _DeprecatingKey(keys.LABEL_KEY)
    RECORDER_KEY = _DeprecatingKey(keys.RECORDER_KEY)
    LICENSE_KEY = _DeprecatingKey(keys.LICENSE_KEY)
    HW_KEY = _DeprecatingKey(keys.HW_KEY)
    DATASET_KEY = _DeprecatingKey(keys.DATASET_KEY)
    TRAILING_BYTES_KEY = _DeprecatingKey(keys.TRAILING_BYTES_KEY)
    METADATA_ONLY_KEY = _DeprecatingKey(keys.METADATA_ONLY_KEY)
    EXTENSIONS_KEY = _DeprecatingKey(keys.EXTENSIONS_KEY)
    DATETIME_KEY = _DeprecatingKey(keys.DATETIME_KEY)
    LATITUDE_KEY = _DeprecatingKey(keys.LATITUDE_KEY)
    LONGITUDE_KEY = _DeprecatingKey(keys.LONGITUDE_KEY)
    UUID_KEY = _DeprecatingKey(keys.UUID_KEY)
    GEOLOCATION_KEY = _DeprecatingKey(keys.GEOLOCATION_KEY)
    COLLECTION_KEY = _DeprecatingKey(keys.COLLECTION_KEY)
    # section structure keys — kept class-level, not promoted to module level
    GLOBAL_KEY = "global"
    CAPTURE_KEY = "captures"
    ANNOTATION_KEY = "annotations"
    # valid key lists
    VALID_GLOBAL_KEYS = keys.VALID_GLOBAL_KEYS
    VALID_CAPTURE_KEYS = keys.VALID_CAPTURE_KEYS
    VALID_ANNOTATION_KEYS = keys.VALID_ANNOTATION_KEYS
    VALID_KEYS = {GLOBAL_KEY: VALID_GLOBAL_KEYS, CAPTURE_KEY: VALID_CAPTURE_KEYS, ANNOTATION_KEY: VALID_ANNOTATION_KEYS}

    def __init__(
        self, metadata=None, data_file=None, global_info=None, skip_checksum=False, map_readonly=True, autoscale=True
    ):
        """
        API for SigMF I/O

        Parameters
        ----------
        metadata: str or dict, optional
            Metadata for associated dataset.
        data_file: str, optional
            Path to associated dataset.
        global_info: dict, optional
            Set global field shortcut if creating new object.
        skip_checksum: bool, default False
            When True will skip calculating hash on data_file (if present) to check against metadata.
        map_readonly: bool, default True
            Indicates whether assignments on the numpy.memmap are allowed.
        autoscale: bool, default True
            If dataset is in a fixed-point representation, scale samples from (min, max) to (-1.0, 1.0)
            for all sample reading operations including slicing.
        """
        super().__init__()
        self.data_file = None
        self.data_buffer = None
        self.sample_count = 0
        self._memmap = None
        self.is_complex_data = False  # numpy.iscomplexobj(self._memmap) is not adequate for fixed-point complex case
        self.autoscale = autoscale

        self.set_metadata(metadata)
        if global_info is not None:
            self.set_global_info(global_info)
        if data_file is not None:
            offset = self._get_ncd_offset()
            self.set_data_file(data_file, skip_checksum=skip_checksum, map_readonly=map_readonly, offset=offset)

    def __len__(self):
        return self._memmap.shape[0]

    def __eq__(self, other):
        """
        Define equality between two `SigMFFile`s.

        Rely on the checksum value in the metadata to decide whether `data_file` is the same since the path of the
        dataset is immaterial to equivalency.
        """
        if isinstance(other, SigMFFile):
            return self._metadata == other._metadata
        return False

    def __getattr__(self, name):
        """
        Enable dynamic attribute access for core global metadata fields.

        Allows convenient access to core metadata fields using attribute notation:
        - `sigmf_file.sample_rate` returns `sigmf_file._metadata["global"]["core:sample_rate"]
        - `sigmf_file.author` returns `sigmf_file._metadata["global"]["core:author"]

        Parameters
        ----------
        name : str
            Attribute name corresponding to a core field (without "core:" prefix).

        Returns
        -------
        value
            The value of the core field from global metadata, or None if not set.

        Raises
        ------
        SigMFAccessError
            If the attribute name doesn't correspond to a valid core global field.
        """
        # iterate through valid global keys to find matching core field
        for key in self.VALID_GLOBAL_KEYS:
            if key.startswith("core:") and key[5:] == name:
                field_value = self.get_global_field(key)
                if field_value is None:
                    raise SigMFAccessError(f"Core field '{key}' does not exist in global metadata")
                return field_value

        # if we get here, the attribute doesn't correspond to a core field
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def __setattr__(self, name, value):
        """
        Enable dynamic attribute setting for core global metadata fields.

        Allows convenient setting of core metadata fields using attribute notation:
        - `sigmf_file.sample_rate = 1000000` sets `sigmf_file._metadata["global"]["core:sample_rate"]
        - `sigmf_file.author = "jane.doe@domain.org"` sets `sigmf_file._metadata["global"]["core:author"]

        Parameters
        ----------
        name : str
            Attribute name. If it corresponds to a core field (without "core:" prefix),
            the value will be set in global metadata. Otherwise, normal attribute setting occurs.
        value
            The value to set for the field.
        """
        # handle regular instance attributes, existing properties, or during initialization
        if (
            name.startswith("_")
            or hasattr(type(self), name)
            or not hasattr(self, "_metadata")
            or self._metadata is None
        ):
            super().__setattr__(name, value)
            return

        # check if this corresponds to a core global field
        for key in self.VALID_GLOBAL_KEYS:
            if key.startswith("core:") and key[5:] == name:
                self.set_global_field(key, value)
                return

        # fall back to normal attribute setting for non-core attributes
        super().__setattr__(name, value)

    def __next__(self):
        """get next batch of samples"""
        if self.iter_position < len(self):
            # normal batch
            value = self.read_samples(start_index=self.iter_position, count=1)
            self.iter_position += 1
            return value

        else:
            # no more data
            raise StopIteration

    def __getitem__(self, sli):
        """
        Enable slicing and indexing into the dataset samples.

        Should match behavior of ndarray.__getitem__() and apply autoscaling similar to read_samples().
        """
        mem = self._memmap[sli]

        # apply autoscaling for fixed-point data when autoscale=True
        if self.autoscale:
            dtype = dtype_info(self.get_global_field(keys.DATATYPE_KEY))
            if dtype["is_fixedpoint"]:
                # extract scaling parameters
                is_unsigned_data = dtype["is_unsigned"]
                component_size = dtype["component_size"]

                # convert to float and apply scaling
                if self.is_complex_data:
                    # for complex data, mem is shaped (..., 2) where last dim is [real, imag]
                    real_part = mem[..., 0].astype(np.float32)
                    imag_part = mem[..., 1].astype(np.float32)

                    # apply scaling to both parts
                    if is_unsigned_data:
                        real_part -= 2 ** (component_size * 8 - 1)
                        imag_part -= 2 ** (component_size * 8 - 1)
                    real_part *= 2 ** -(component_size * 8 - 1)
                    imag_part *= 2 ** -(component_size * 8 - 1)

                    # combine into complex numbers
                    data = real_part + 1.0j * imag_part
                else:
                    # for real data, direct scaling
                    data = mem.astype(np.float32)
                    if is_unsigned_data:
                        data -= 2 ** (component_size * 8 - 1)
                    data *= 2 ** -(component_size * 8 - 1)

                return data

        # handle complex data type conversion if _return_type is set (no autoscaling was applied)
        if self._return_type is not None:
            return mem[..., 0].astype(self._return_type) + 1.0j * mem[..., 1].astype(self._return_type)

        # return raw data (no autoscaling, no complex conversion needed)
        return mem

    def get_num_channels(self):
        """Return integer number of channels."""
        warnings.warn(
            "get_num_channels() is deprecated and will be removed in a future version of sigmf. "
            "Use the 'num_channels' attribute instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.num_channels

    def _is_conforming_dataset(self):
        """
        The dataset is non-conforming if the datafile contains non-sample bytes
        which means global trailing_bytes field is zero or not set, all captures
        `header_bytes` fields are zero or not set. Because we do not necessarily
        know the filename no means of verifying the meta/data filename roots
        match, but this will also check that a data file exists.

        Returns
        -------
        `True` if the dataset is conforming to SigMF, `False` otherwise
        """
        if self.get_global_field(keys.TRAILING_BYTES_KEY, 0):
            return False
        for capture in self.get_captures():
            # check for any non-zero `header_bytes` fields in captures segments
            if capture.get(keys.HEADER_BYTES_KEY, 0):
                return False
        if self.data_file is not None and not self.data_file.is_file:
            return False
        # if we get here, the file exists and is conforming
        return True

    def _get_ncd_offset(self):
        """
        Detect Non-Conforming Dataset files and return the appropriate header offset.

        For NCD files that reference external non-SigMF files (e.g., WAV), the
        core:header_bytes field indicates how many bytes to skip to reach the
        actual sample data.

        Returns
        -------
        int
            Byte offset to apply when reading the dataset file. 0 for conforming datasets.
        """
        if self._is_conforming_dataset():
            return 0

        # check if this is an NCD with core:dataset and header_bytes
        captures = self.get_captures()
        dataset_field = self.get_global_field(keys.DATASET_KEY)
        if dataset_field and captures and keys.HEADER_BYTES_KEY in captures[0]:
            return captures[0][keys.HEADER_BYTES_KEY]

        return 0

    def get_schema(self):
        """
        Return a schema object valid for the current metadata
        """
        if self.schema is None:
            version = self.get_global_field(keys.VERSION_KEY)
            self.schema = schema.get_schema(version)
        return self.schema

    def set_metadata(self, metadata):
        """
        Read provided metadata as either None (empty), string, bytes, or dictionary.

        If an existing core:version is present, it is preserved in the declared_version
        property, but the metadata will always report the current library version.
        """
        if metadata is None:
            # Create empty
            self._metadata = {self.GLOBAL_KEY: {}, self.CAPTURE_KEY: [], self.ANNOTATION_KEY: []}
            self._declared_version = None
        elif isinstance(metadata, dict):
            self._metadata = copy.deepcopy(metadata)
            self._declared_version = self._metadata.get(self.GLOBAL_KEY, {}).get(keys.VERSION_KEY)
        elif isinstance(metadata, (str, bytes)):
            self._metadata = json.loads(metadata)
            self._declared_version = self._metadata.get(self.GLOBAL_KEY, {}).get(keys.VERSION_KEY)
        else:
            raise SigMFError("Unable to interpret provided metadata.")

        # ensure fields required for parsing are present or use defaults
        if self.get_global_field(keys.NUM_CHANNELS_KEY) is None:
            self.set_global_field(keys.NUM_CHANNELS_KEY, 1)
        if self.get_global_field(keys.OFFSET_KEY) is None:
            self.set_global_field(keys.OFFSET_KEY, 0)

        # set version to current (object operates per current spec and always writes current version)
        self.set_global_field(keys.VERSION_KEY, __specification__)

    def set_global_info(self, new_global):
        """
        Recursively override existing global metadata with new global metadata.
        """
        self._metadata[self.GLOBAL_KEY] = dict_merge(self._metadata[self.GLOBAL_KEY], new_global)

    def get_global_info(self):
        """
        Returns a dictionary with all the global info.
        """
        try:
            return self._metadata.get(self.GLOBAL_KEY, {})
        except AttributeError:
            return {}

    def set_global_field(self, key, value):
        """
        Inserts a value into the global field.
        """
        self._metadata[self.GLOBAL_KEY][key] = value

    def get_global_field(self, key, default=None):
        """
        Return a field from the global info, or default if the field is not set.
        """
        return self._metadata[self.GLOBAL_KEY].get(key, default)

    @property
    def declared_version(self) -> str | None:
        """
        Return the core:version that may have been present in the metadata when this
        SigMFFile was loaded, before normalization to the current spec.
        """
        return self._declared_version

    def add_capture(self, start_index, metadata=None):
        """
        Insert capture info for sample starting at start_index.
        If there is already capture info for this index, metadata will be merged
        with the existing metadata, overwriting keys if they were previously set.
        """
        if start_index < self.offset:
            raise SigMFAccessError("Capture start_index cannot be less than dataset start offset.")
        capture_list = self._metadata[self.CAPTURE_KEY]
        new_capture = metadata or {}
        new_capture[keys.SAMPLE_START_KEY] = start_index
        # merge if capture exists
        merged = False
        for idx, existing_capture in enumerate(self._metadata[self.CAPTURE_KEY]):
            if existing_capture[keys.SAMPLE_START_KEY] == start_index:
                self._metadata[self.CAPTURE_KEY][idx] = dict_merge(existing_capture, new_capture)
                merged = True
        if not merged:
            capture_list += [new_capture]
        # sort captures by start_index
        self._metadata[self.CAPTURE_KEY] = sorted(
            capture_list,
            key=lambda item: item[keys.SAMPLE_START_KEY],
        )
        # capture `header_bytes` changes how many bytes of the dataset are sample
        # data, so a cached sample count must be recomputed when a dataset is set
        if self.data_file is not None or self.data_buffer is not None:
            self._check_byte_budget(sum([c.get(keys.HEADER_BYTES_KEY, 0) for c in self.get_captures()]))
            self._count_samples()

    def get_captures(self):
        """
        Returns a list of dictionaries representing all captures.
        """
        return self._metadata.get(self.CAPTURE_KEY, [])

    def get_capture_info(self, index):
        """
        Returns a dictionary containing all the capture information at sample index.
        """
        if index < self.offset:
            raise SigMFAccessError("Sample index cannot be less than dataset start offset.")
        captures = self._metadata.get(self.CAPTURE_KEY, [])
        if len(captures) == 0:
            raise SigMFAccessError("No captures in metadata.")
        cap_info = captures[0]
        for capture in captures:
            if capture[keys.SAMPLE_START_KEY] > index:
                break
            cap_info = capture
        return cap_info

    def get_capture_start(self, index):
        """
        Returns a the start sample index of a given capture, will raise
        SigMFAccessError if this field is missing.
        """
        start = self.get_captures()[index].get(keys.SAMPLE_START_KEY)
        if start is None:
            raise SigMFAccessError("Capture {} does not have required {} key".format(index, keys.SAMPLE_START_KEY))
        return start

    def get_capture_byte_boundaries(self, index):
        """
        Returns a tuple of the file byte range in a dataset of a given SigMF
        capture of the form [start, stop). This function works on either
        compliant or noncompliant SigMF Recordings.
        """
        if index >= len(self.get_captures()):
            raise SigMFAccessError(
                "Invalid captures index {} (only {} captures in Recording)".format(index, len(self.get_captures()))
            )

        start_byte = 0
        prev_start_sample = self.offset
        for ii, capture in enumerate(self.get_captures()):
            start_byte += capture.get(keys.HEADER_BYTES_KEY, 0)
            start_byte += (self.get_capture_start(ii) - prev_start_sample) * self.get_sample_size() * self.num_channels
            prev_start_sample = self.get_capture_start(ii)
            if ii >= index:
                break

        end_byte = start_byte
        if index == len(self.get_captures()) - 1:  # last captures...data is the rest of the file
            if self.data_size_bytes is not None:
                file_size = self.data_size_bytes
            elif self.data_file is not None:
                file_size = self.data_file.stat().st_size
            elif self.data_buffer is not None:
                file_size = len(self.data_buffer.getbuffer())
            else:
                raise SigMFFileError("Neither data_file nor data_buffer is available")
            end_byte = file_size - self.get_global_field(keys.TRAILING_BYTES_KEY, 0)
        else:
            end_byte += (
                (self.get_capture_start(index + 1) - self.get_capture_start(index))
                * self.get_sample_size()
                * self.num_channels
            )
        return (start_byte, end_byte)

    def get_capture_byte_boundarys(self, index):
        warnings.warn(
            "get_capture_byte_boundarys() is deprecated and will be removed in a future version of sigmf. "
            "Use get_capture_byte_boundaries() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.get_capture_byte_boundaries(index)

    def add_annotation(self, start_index, length=None, metadata=None):
        """
        Insert annotation at start_index with length (if != None).
        """
        if start_index < self.offset:
            raise SigMFAccessError("Annotation start_index cannot be less than dataset start offset.")

        new_annot = metadata or {}
        new_annot[keys.SAMPLE_START_KEY] = start_index
        if length is not None:
            if length < 0:
                raise SigMFAccessError("Annotation `length` must be >= 0")
            new_annot[keys.SAMPLE_COUNT_KEY] = length

        self._metadata[self.ANNOTATION_KEY] += [new_annot]
        # sort annotations by start_index
        self._metadata[self.ANNOTATION_KEY] = sorted(
            self._metadata[self.ANNOTATION_KEY],
            key=lambda item: item[keys.SAMPLE_START_KEY],
        )

    def get_annotations(self, index=None):
        """
        Get relevant annotations from metadata.

        Parameters
        ----------
        index : int, default None
            If provided returns all annotations that include this sample index.
            When omitted returns all annotations.

        Returns
        -------
        list of dict
            Each dictionary contains one annotation for the sample at `index`.
        """
        annotations = self._metadata.get(self.ANNOTATION_KEY, [])
        if index is None:
            return annotations

        annotations_including_index = []
        for annotation in annotations:
            if index < annotation[keys.SAMPLE_START_KEY]:
                # index is before annotation starts -> skip
                continue
            if keys.SAMPLE_COUNT_KEY in annotation:
                # Annotation includes sample_count -> check end index
                if index >= annotation[keys.SAMPLE_START_KEY] + annotation[keys.SAMPLE_COUNT_KEY]:
                    # index is after annotation end -> skip
                    continue

            annotations_including_index.append(annotation)
        return annotations_including_index

    def get_sample_size(self):
        """
        Determines the size of a sample, in bytes, from the datatype of this set.
        For complex data, a 'sample' includes both the real and imaginary part.
        """
        return dtype_info(self.datatype)["sample_size"]

    def _get_total_byte_count(self) -> int:
        """Return the total size in bytes of the dataset source (file or buffer)."""
        if self.data_file is not None:
            return self.data_file.stat().st_size
        if self.data_buffer is not None:
            return len(self.data_buffer.getbuffer())
        return 0

    def _check_byte_budget(self, skipped_bytes: int) -> None:
        """Raise if the dataset is smaller than the header/trailing bytes its metadata says to skip."""
        if self.data_file is None and self.data_buffer is None:
            return
        trailing_bytes = self.get_global_field(keys.TRAILING_BYTES_KEY, 0)
        total_bytes = self._get_total_byte_count()
        if skipped_bytes + trailing_bytes > total_bytes:
            raise SigMFFileError(
                f"Dataset is {total_bytes} bytes but its metadata skips {skipped_bytes} header "
                f"and {trailing_bytes} trailing bytes."
            )

    def _count_samples(self):
        """
        Count, set, and return the total number of samples in the data file.
        If there is no data file but there are annotations, use the sample_count
        from the annotation with the highest end index. If there are no annotations,
        use 0.

        For complex data, a 'sample' includes both the real and imaginary part.
        """
        if self.data_file is None and self.data_buffer is None:
            sample_count = self._get_sample_count_from_annotations()
        else:
            # if data_size_bytes is explicitly set, use it directly (already represents sample data size)
            if self.data_size_bytes is not None:
                sample_bytes = self.data_size_bytes
            else:
                # calculate from file size, subtracting header and trailing bytes
                header_bytes = sum([c.get(keys.HEADER_BYTES_KEY, 0) for c in self.get_captures()])
                trailing_bytes = self.get_global_field(keys.TRAILING_BYTES_KEY, 0)
                sample_bytes = self._get_total_byte_count() - trailing_bytes - header_bytes

            total_sample_size = self.get_sample_size() * self.num_channels
            sample_count, remainder = divmod(sample_bytes, total_sample_size)
            if remainder:
                warnings.warn(
                    "Data source does not contain an integer number of samples across channels, it may be invalid."
                )
            if self._get_sample_count_from_annotations() > sample_count:
                warnings.warn("Data source ends before the final annotation in the corresponding SigMF metadata.")
        self.sample_count = sample_count
        return sample_count

    def _get_sample_count_from_annotations(self):
        """
        Returns the number of samples based on annotation with highest end index.
        NOTE: Annotations are ordered by SAMPLE_START_KEY and not end index, so we
        need to go through all annotations
        """
        annon_sample_count = []
        for annon in self.get_annotations():
            if keys.SAMPLE_COUNT_KEY in annon:
                # Annotation with sample_count
                annon_sample_count.append(annon[keys.SAMPLE_START_KEY] + annon[keys.SAMPLE_COUNT_KEY])
            else:
                # Annotation without sample_count - sample count must be at least sample_start
                annon_sample_count.append(annon[keys.SAMPLE_START_KEY])

        if annon_sample_count:
            return max(annon_sample_count)
        else:
            return 0

    def calculate_hash(self):
        """
        Calculates the hash of the data file and adds it to the global section.
        Also returns a string representation of the hash.
        """
        old_hash = self.get_global_field(keys.SHA512_KEY)
        if self.data_file is not None:
            new_hash = hashing.calculate_sha512(filename=self.data_file)
        else:
            new_hash = hashing.calculate_sha512(fileobj=self.data_buffer)
        if old_hash is not None:
            if old_hash != new_hash:
                raise SigMFFileError("Calculated file hash does not match associated metadata.")

        self.set_global_field(keys.SHA512_KEY, new_hash)
        return new_hash

    def set_data_file(
        self, data_file=None, data_buffer=None, skip_checksum=False, offset=0, size_bytes=None, map_readonly=True
    ):
        """
        Set the datafile path, then recalculate sample count.
        Update the hash and return the hash string if enabled.
        """
        if self.get_global_field(keys.DATATYPE_KEY) is None:
            raise SigMFFileError("Error setting data file, the DATATYPE_KEY must be set in the global metadata first.")

        self.data_file = Path(data_file) if data_file else None
        self.data_buffer = data_buffer
        self.data_offset = offset
        self.data_size_bytes = size_bytes
        self._check_byte_budget(offset)
        self._count_samples()

        dtype = dtype_info(self.get_global_field(keys.DATATYPE_KEY))
        self.is_complex_data = dtype["is_complex"]
        num_channels = self.num_channels
        self.ndim = 1 if (num_channels < 2) else 2

        complex_int_separates = dtype["is_complex"] and dtype["is_fixedpoint"]
        mapped_dtype_size = dtype["component_size"] if complex_int_separates else dtype["sample_size"]
        # bound the map to the sample data so that Non-Conforming Dataset header/trailing bytes are not exposed as samples
        mapped_bytes = size_bytes
        if mapped_bytes is None and (self.data_file is not None or self.data_buffer is not None):
            trailing_bytes = self.get_global_field(keys.TRAILING_BYTES_KEY, 0)
            mapped_bytes = self._get_total_byte_count() - offset - trailing_bytes
        mapped_length = None if mapped_bytes is None else mapped_bytes // mapped_dtype_size
        mapped_reshape = (-1,)  # we can't use -1 in mapped_length ...
        if num_channels > 1:
            mapped_reshape = mapped_reshape + (num_channels,)
        if complex_int_separates:
            # There is no corresponding numpy type, so we'll have to add another axis, with length of 2
            mapped_reshape = mapped_reshape + (2,)
        self._return_type = dtype["memmap_convert_type"]
        common_args = {"dtype": dtype["memmap_map_type"], "offset": offset}
        try:
            if self.data_file is not None:
                open_mode = "r" if map_readonly else "r+"
                memmap_shape = None if mapped_length is None else (mapped_length,)
                raveled = np.memmap(self.data_file, mode=open_mode, shape=memmap_shape, **common_args)
            elif self.data_buffer is not None:
                buffer_count = -1 if mapped_length is None else mapped_length
                raveled = np.frombuffer(self.data_buffer.getbuffer(), count=buffer_count, **common_args)
            else:
                raise SigMFFileError("In sigmffile.set_data_file(), either data_file or data_buffer must be not None")
        except SigMFFileError:  # TODO include likely exceptions here
            warnings.warn("Failed to create data array from memory-map-file or buffer!")
        else:
            self._memmap = raveled.reshape(mapped_reshape)
            self.shape = self._memmap.shape if (self._return_type is None) else self._memmap.shape[:-1]

        if self.data_file is not None:
            file_name = self.data_file.name
            ext = self.data_file.suffix
            if ext.lower() != SIGMF_DATASET_EXT:
                self.set_global_field(keys.DATASET_KEY, file_name)

        if skip_checksum:
            return None
        return self.calculate_hash()

    def validate(self):
        """
        Check schema and throw error if issue.
        """
        validate.validate(self._metadata, self.get_schema())

    def archive(self, name=None, fileobj=None, compression=None, overwrite=False):
        """Dump contents to SigMF archive format.

        `name` and `fileobj` are passed to SigMFArchive and are defined there.

        Parameters
        ----------
        name : str, optional
            Name of the archive file to create. If None, a temporary file will be created.
        fileobj : file-like object, optional
            A file-like object to write the archive to. If None, a file will be created at `name`.
        compression : str, optional
            Compression type: "gz", "xz", "zip", or None (default).
            If None and `name` has a recognized compressed extension,
            compression is auto-detected from the extension.
        overwrite : bool, default False
            If False, raise exception if archive file already exists.
        """
        archive = SigMFArchive(self, name, fileobj, compression=compression, overwrite=overwrite)
        return archive.path

    def tofile(self, file_path, pretty=True, toarchive=False, compression=None, skip_validate=False, overwrite=False):
        """
        Write metadata file or archive based on file extension.

        The file extension determines the output format:
        - No extension or other extension → `.sigmf-meta` file (and `.sigmf-data` if data_buffer exists)
        - `.sigmf` → uncompressed archive
        - `.sigmf.gz`, `.sigmf.xz`, `.sigmf.zip` → compressed archive

        Parameters
        ----------
        file_path : string
            Location to save. Extension determines output format.
        pretty : bool, default True
            When True will write human-readable JSON, otherwise flat JSON.
        toarchive : bool, default False
            If True, forces archive creation (writes metadata and data to archive) regardless of file extension.
        compression : str, optional
            Compression type: "gz", "xz", "zip", or None.
            If specified, must match file extension if extension implies compression.
            If no archive extension is present, creates a compressed archive.
        skip_validate : bool, default False
            Skip validation of metadata before writing.
        overwrite : bool, default False
            If False, raise exception if output file already exists.

        Examples
        --------
        >>> import numpy as np
        >>> import tempfile
        >>> from pathlib import Path
        >>> import sigmf
        >>> meta = sigmf.fromarray(np.arange(16, dtype=np.float32))
        >>> tmpdir = Path(tempfile.mkdtemp())
        >>> meta.tofile(tmpdir / 'recording')                # creates recording.sigmf-meta and recording.sigmf-data pair
        >>> meta.tofile(tmpdir / 'recording.sigmf')          # creates recording.sigmf (archive)
        >>> meta.tofile(tmpdir / 'recording.sigmf.gz')       # creates recording.sigmf.gz (compressed)
        >>> meta.tofile(tmpdir / 'other', compression='xz')  # creates other.sigmf.xz
        """
        if not skip_validate:
            self.validate()

        path = Path(file_path)

        # auto-detect compression from extension
        detected_compression = _detect_compression(path)
        if detected_compression is not None:
            if compression is not None and compression != detected_compression:
                raise SigMFFileError(
                    f"Extension implies '{detected_compression}' compression but compression='{compression}' was specified."
                )
            compression = detected_compression
            toarchive = True

        # auto-detect archive from .sigmf extension
        if path.name.lower().endswith(SIGMF_ARCHIVE_EXT):
            toarchive = True

        # compression implies archive
        if compression is not None:
            toarchive = True

        if toarchive:
            # pass the original file_path to archive() so it handles extension properly
            self.archive(file_path, compression=compression, overwrite=overwrite)
        else:
            # write metadata file (and data file if data_buffer exists)
            fns = get_sigmf_filenames(file_path)
            if not overwrite and fns["meta_fn"].exists():
                raise SigMFFileExistsError(fns["meta_fn"], "Metadata file")
            with open(fns["meta_fn"], "w") as fp:
                self.dump(fp, pretty=pretty)
                fp.write("\n")  # text files should end in carriage return

            # write data file if data_buffer exists
            if self.data_buffer is not None:
                if not overwrite and fns["data_fn"].exists():
                    raise SigMFFileExistsError(fns["data_fn"], "Data file")
                with open(fns["data_fn"], "wb") as fp:
                    fp.write(self.data_buffer.getbuffer())

    def read_samples_in_capture(self, index=0):
        """
        Reads samples from the specified captures segment in its entirety.

        Parameters
        ----------
        index : int, default 0
            Captures segment to read samples from.
        autoscale : bool, default True
            If dataset is in a fixed-point representation, scale samples from (min, max) to (-1.0, 1.0)

        Returns
        -------
        data : ndarray
            Samples are returned as an array of float or complex, with number of dimensions equal to NUM_CHANNELS_KEY.
        """
        cb = self.get_capture_byte_boundaries(index)
        if (cb[1] - cb[0]) % (self.get_sample_size() * self.num_channels):
            warnings.warn(
                f"Capture `{index}` in `{self.data_file}` does not contain "
                "an integer number of samples across channels. It may be invalid."
            )

        return self._read_datafile(cb[0], (cb[1] - cb[0]) // self.get_sample_size())

    def read_samples(self, start_index=0, count=-1):
        """
        Reads the specified number of samples starting at the specified index from the associated data file.

        Parameters
        ----------
        start_index : int, default 0
            Starting sample index from which to read.
        count : int, default -1
            Number of samples to read. -1 will read whole file.

        Returns
        -------
        data : ndarray
            Samples are returned as an array of float or complex, with number of dimensions equal to NUM_CHANNELS_KEY.
            Scaling behavior depends on the autoscale parameter set during construction.
        """
        if count == 0:
            raise IOError("Number of samples must be greater than zero, or -1 for all samples.")
        elif count == -1:
            count = self.sample_count - start_index
        elif start_index + count > self.sample_count:
            raise IOError("Cannot read beyond EOF.")
        if self.data_file is None and not isinstance(self.data_buffer, io.BytesIO):
            if self.get_global_field(keys.METADATA_ONLY_KEY, False):
                # only if data_file is `None` allows access to dynamically generated datsets
                raise SigMFFileError("Cannot read samples from a metadata only distribution.")
            else:
                raise SigMFFileError("No signal data file has been associated with the metadata.")
        first_byte = start_index * self.get_sample_size() * self.num_channels
        return self._read_datafile(first_byte, count * self.num_channels)

    def _read_datafile(self, first_byte, nitems):
        """
        internal function for reading samples from datafile
        """
        dtype = dtype_info(self.get_global_field(keys.DATATYPE_KEY))
        self.is_complex_data = dtype["is_complex"]
        is_fixedpoint_data = dtype["is_fixedpoint"]
        is_unsigned_data = dtype["is_unsigned"]
        data_type_in = dtype["sample_dtype"]
        component_size = dtype["component_size"]

        data_type_out = np.dtype("f4") if not self.is_complex_data else np.dtype("f4, f4")
        num_channels = self.num_channels

        if self.data_file is not None:
            fp = open(self.data_file, "rb")
            # account for data_offset when seeking (important for NCDs)
            seek_position = first_byte + getattr(self, "data_offset", 0)
            fp.seek(seek_position, 0)
            data = np.fromfile(fp, dtype=data_type_in, count=nitems)
        elif self.data_buffer is not None:
            # handle offset for data_buffer like we do for data_file
            buffer_data = self.data_buffer.getbuffer()[first_byte + getattr(self, "data_offset", 0) :]
            data = np.frombuffer(buffer_data, dtype=data_type_in, count=nitems)
        else:
            data = self._memmap

        if num_channels != 1:
            # return reshaped view for num_channels
            # first dimension will be double size if `is_complex_data`
            data = data.reshape(data.shape[0] // num_channels, num_channels)
        data = data.astype(data_type_out)
        if self.autoscale and is_fixedpoint_data:
            data = data.view(np.dtype("f4"))
            if is_unsigned_data:
                data -= 2 ** (component_size * 8 - 1)
            data *= 2 ** -(component_size * 8 - 1)
            data = data.view(data_type_out)
        if self.is_complex_data:
            data = data.view(np.complex64)

        if self.data_file is not None:
            fp.close()

        return data


class SigMFCollection(SigMFMetafile):
    # field key constants — access via sigmf.XYZ_KEY; class-level access is deprecated
    VERSION_KEY = _DeprecatingKey(keys.VERSION_KEY)
    DESCRIPTION_KEY = _DeprecatingKey(keys.DESCRIPTION_KEY)
    AUTHOR_KEY = _DeprecatingKey(keys.AUTHOR_KEY)
    COLLECTION_DOI_KEY = _DeprecatingKey(keys.COLLECTION_DOI_KEY)
    LICENSE_KEY = _DeprecatingKey(keys.LICENSE_KEY)
    EXTENSIONS_KEY = _DeprecatingKey(keys.EXTENSIONS_KEY)
    STREAMS_KEY = _DeprecatingKey(keys.STREAMS_KEY)
    # section structure key — kept class-level (value differs from SigMFFile.COLLECTION_KEY)
    COLLECTION_KEY = "collection"
    # valid key lists
    VALID_COLLECTION_KEYS = keys.VALID_COLLECTION_KEYS
    VALID_KEYS = {COLLECTION_KEY: VALID_COLLECTION_KEYS}

    def __init__(
        self, metafiles: list | None = None, metadata: dict | None = None, base_path=None, skip_checksums: bool = False
    ) -> None:
        """
        Create a SigMF Collection object.

        Parameters
        ----------
        metafiles: list, optional
            A list of SigMF metadata filenames objects comprising the Collection.
            There should be at least one file.
        metadata: dict, optional
            Collection metadata to use, if not provided this will populate a minimal set of default metadata.
            The `core:streams` field will be regenerated automatically.
        base_path : str | bytes | PathLike, optional
            Base path of the collection recordings.
        skip_checksums : bool, optional
            If true will skip calculating checksum on datasets.

        Raises
        ------
        SigMFError
            If metadata files do not exist.
        """
        super().__init__()
        self.skip_checksums = skip_checksums
        # SigMFFile objects loaded from an archive, keyed by stream name;
        # populated by SigMFArchiveReader for collection archives
        self._archive_streams = {}

        if base_path is None:
            self.base_path = Path("")
        else:
            self.base_path = Path(base_path)

        if metadata is None:
            self._metadata = {self.COLLECTION_KEY: {}}
            self._metadata[self.COLLECTION_KEY][keys.STREAMS_KEY] = []
        else:
            self._metadata = metadata

        if metafiles is None:
            self.metafiles = []
        else:
            self.set_streams(metafiles)

        # set version to current implementation
        self.set_collection_field(keys.VERSION_KEY, __specification__)

        if not self.skip_checksums:
            self.verify_stream_hashes()

    def __len__(self) -> int:
        """
        The length of a collection is the number of streams.
        """
        return len(self.get_stream_names())

    def __iter__(self):
        """Iterate over Recordings in collection stream order."""
        return (self.get_SigMFFile(stream_name=name) for name in self.get_stream_names())

    def __getitem__(self, index):
        """Return a Recording by index, or a list of Recordings for a slice."""
        names = self.get_stream_names()
        if isinstance(index, slice):
            return [self.get_SigMFFile(stream_name=name) for name in names[index]]
        return self.get_SigMFFile(stream_name=names[index])

    def verify_stream_hashes(self) -> None:
        """
        Compares the stream hashes in the collection metadata to the metadata files.

        Raises
        ------
        SigMFFileError
            If any dataset checksums do not match saved metadata.
        """
        streams = self.get_collection_field(keys.STREAMS_KEY, [])
        for stream in streams:
            old_hash = stream.get("hash")
            metafile_name = get_sigmf_filenames(stream.get("name"))["meta_fn"]
            metafile_path = self.base_path / metafile_name
            if Path.is_file(metafile_path):
                new_hash = hashing.calculate_sha512(filename=metafile_path)
                if old_hash != new_hash:
                    raise SigMFFileError(
                        f"Calculated file hash for {metafile_path} does not match collection metadata."
                    )

    def set_streams(self, metafiles: list) -> None:
        """
        Configures the collection `core:streams` field from the specified list of metafiles.
        """
        self.metafiles = metafiles
        streams = []
        for metafile in self.metafiles:
            metafile_path = self.base_path / metafile
            if metafile.endswith(".sigmf-meta") and Path.is_file(metafile_path):
                stream = {
                    # name must be string here to be serializable later
                    "name": str(get_sigmf_filenames(metafile)["base_fn"]),
                    "hash": hashing.calculate_sha512(filename=metafile_path),
                }
                streams.append(stream)
            else:
                raise SigMFFileError(f"Specifed stream file {metafile_path} is not a valid SigMF Metadata file")
        self.set_collection_field(keys.STREAMS_KEY, streams)

    def get_stream_names(self) -> list:
        """
        Returns a list of `name` object(s) from the `collection` level `core:streams` metadata.
        """
        return [s.get("name") for s in self.get_collection_field(keys.STREAMS_KEY, [])]

    def set_collection_info(self, new_collection: dict) -> None:
        """
        Overwrite the collection info with a new dictionary.
        """
        self._metadata[self.COLLECTION_KEY] = new_collection.copy()

    def get_collection_info(self) -> dict:
        """
        Returns a dictionary with all the collection info.
        """
        try:
            return self._metadata.get(self.COLLECTION_KEY, {})
        except AttributeError:
            return {}

    def set_collection_field(self, key: str, value) -> None:
        """
        Inserts a value into the collection field.
        """
        self._metadata[self.COLLECTION_KEY][key] = value

    def get_collection_field(self, key: str, default=None):
        """
        Return a field from the collection info, or default if the field is not set.
        """
        return self._metadata[self.COLLECTION_KEY].get(key, default)

    def validate(self) -> None:
        """
        Check collection metadata against the collection schema.

        Raises
        ------
        jsonschema.exceptions.ValidationError
            If the collection metadata is invalid.
        """
        import jsonschema

        jsonschema.validators.validate(
            instance=self._metadata,
            schema=schema.get_schema(schema_file=schema.SCHEMA_COLLECTION),
        )

    def archive(self, name=None, fileobj=None, compression=None, overwrite=False):
        """Dump this collection and all of its Recordings to a SigMF archive.

        `name`, `fileobj`, `compression` and `overwrite` are passed to
        `SigMFCollectionArchive` and are defined there. The archive contains
        the `.sigmf-collection` file in its top-level directory together
        with the metadata and dataset files of every stream.

        Returns
        -------
        Path
            Path of the archive file that was created.
        """
        archive = SigMFCollectionArchive(self, name, fileobj, compression=compression, overwrite=overwrite)
        return archive.path

    def tofile(self, file_path, pretty: bool = True, overwrite: bool = False, compression=None) -> None:
        """
        Write collection file, or a SigMF archive containing the whole collection.

        The file extension determines the output format:
        - No extension or `.sigmf-collection` → `.sigmf-collection` file only
        - `.sigmf` → uncompressed archive with all Recordings
        - `.sigmf.gz`, `.sigmf.xz`, `.sigmf.zip` → compressed archive

        Parameters
        ----------
        file_path : string
            Location to save. Extension determines output format.
        pretty : bool, default True
            When True will write more human-readable output, otherwise will be flat JSON.
            Only applies to the plain collection file; archives are always pretty.
        overwrite : bool, default False
            If False, raise exception if output file already exists.
        compression : str, optional
            Compression type: "gz", "xz", "zip", or None. If specified, an
            archive is created and the compression must match the file
            extension if the extension implies a compression type.
        """
        path = Path(file_path)
        if compression is not None or path.name.lower().endswith(tuple(keys.SIGMF_ARCHIVE_EXTS)):
            self.archive(file_path, compression=compression, overwrite=overwrite)
            return

        filenames = get_sigmf_filenames(file_path)

        # check if collection file exists
        if not overwrite and filenames["collection_fn"].exists():
            raise SigMFFileExistsError(filenames["collection_fn"], "Collection file")

        with open(filenames["collection_fn"], "w") as handle:
            self.dump(handle, pretty=pretty)
            handle.write("\n")  # text files should end in carriage return

    def get_SigMFFile(self, stream_name=None, stream_index=None):
        """
        Returns the SigMFFile instance of the specified stream if it exists, or None.
        """
        if stream_name is not None and stream_name not in self.get_stream_names():
            # invalid stream name
            return
        if stream_index is not None and stream_index < len(self):
            stream_name = self.get_stream_names()[stream_index]
        if stream_name is not None:
            if stream_name in self._archive_streams:
                return self._archive_streams[stream_name]
            metafile = get_sigmf_filenames(stream_name)["meta_fn"]
            metafile_path = self.base_path / metafile
            return fromfile(metafile_path, skip_checksum=self.skip_checksums)


def dtype_info(datatype):
    """
    Parses a datatype string conforming to the SigMF spec and returns a dict
    of values describing the format.

    Keyword arguments:
    datatype -- a SigMF-compliant datatype string
    """
    if datatype is None:
        raise SigMFFileError("Invalid datatype 'None'.")
    output_info = {}
    dtype = datatype.lower()

    is_unsigned_data = "u" in datatype
    is_complex_data = "c" in datatype
    is_fixedpoint_data = "f" not in datatype

    dtype = datatype.lower().split("_")

    byte_order = ""
    if len(dtype) == 2:
        if dtype[1][0] == "l":
            byte_order = "<"
        elif dtype[1][0] == "b":
            byte_order = ">"
        else:
            raise SigMFFileError("Unrecognized endianness specifier: '{}'".format(dtype[1]))
    dtype = dtype[0]
    if "64" in dtype:
        sample_size = 8
    elif "32" in dtype:
        sample_size = 4
    elif "16" in dtype:
        sample_size = 2
    elif "8" in dtype:
        sample_size = 1
    else:
        raise SigMFFileError("Unrecognized datatype: '{}'".format(dtype))
    component_size = sample_size
    if is_complex_data:
        sample_size *= 2
    sample_size = int(sample_size)

    data_type_str = byte_order
    data_type_str += "f" if not is_fixedpoint_data else "u" if is_unsigned_data else "i"
    data_type_str += str(component_size)

    memmap_convert_type = None
    if is_complex_data:
        data_type_str = ",".join((data_type_str, data_type_str))
        memmap_map_type = byte_order
        if is_fixedpoint_data:
            memmap_map_type += ("u" if is_unsigned_data else "i") + str(component_size)
            memmap_convert_type = byte_order + "c8"
        else:
            memmap_map_type += "c" + str(sample_size)
    else:
        memmap_map_type = data_type_str

    data_type_in = np.dtype(data_type_str)
    output_info["sample_dtype"] = data_type_in
    output_info["component_dtype"] = data_type_in["f0"] if is_complex_data else data_type_in
    output_info["sample_size"] = sample_size
    output_info["component_size"] = component_size
    output_info["is_complex"] = is_complex_data
    output_info["is_unsigned"] = is_unsigned_data
    output_info["is_fixedpoint"] = is_fixedpoint_data
    output_info["memmap_map_type"] = memmap_map_type
    output_info["memmap_convert_type"] = memmap_convert_type
    return output_info


def get_dataset_filename_from_metadata(meta_fn, metadata=None):
    """
    Parse provided metadata and return the expected data filename.

    In the case of a metadata-only distribution, or if the file does not exist,
    this will return ``None``.

    Priority for conflicting datasets:

    1. Use the file in the ``DATASET_KEY`` field (non-compliant dataset) if it exists.
    2. Use the file named ``<stem>.SIGMF_DATASET_EXT`` if it exists.
    3. Return ``None`` (may be a metadata-only distribution).
    """
    compliant_filename = get_sigmf_filenames(meta_fn)["data_fn"]
    noncompliant_filename = metadata["global"].get(keys.DATASET_KEY, None)

    if noncompliant_filename:
        if Path.is_file(compliant_filename):
            warnings.warn(
                f"{keys.DATASET_KEY} is defined but compliant dataset `{compliant_filename}` exists; "
                f"using `{noncompliant_filename}` specified by {keys.DATASET_KEY}"
            )
        dir_path = Path(meta_fn).parent
        noncompliant_data_file_path = Path.joinpath(dir_path, noncompliant_filename)
        if Path.is_file(noncompliant_data_file_path):
            if metadata["global"].get(keys.METADATA_ONLY_KEY, False):
                raise SigMFFileError(
                    f"Schema defines {keys.DATASET_KEY} "
                    f"but {keys.METADATA_ONLY_KEY} also exists; using `{noncompliant_filename}`"
                )
            return noncompliant_data_file_path
        else:
            raise SigMFFileError(
                f"Non-Compliant Dataset `{noncompliant_filename}` is specified in {keys.DATASET_KEY} "
                "but does not exist!"
            )
    elif Path.is_file(compliant_filename):
        return compliant_filename
    return None


def fromarray(data):
    """
    Create a SigMFFile from a numpy array.

    Convenience function that infers the SigMF datatype from the numpy dtype
    and creates an in-memory SigMFFile with a single capture at index 0. The
    returned object can then be written to disk using ``tofile()`` or
    ``archive()``. For full control over captures, annotations, and global
    fields, use ``SigMFFile`` directly.

    Parameters
    ----------
    data : np.ndarray
        Signal samples.

    Returns
    -------
    SigMFFile
        The SigMFFile object with in-memory data and metadata.

    Examples
    --------
    >>> import numpy as np
    >>> import sigmf, tempfile
    >>> from pathlib import Path
    >>> data = (np.random.randn(16) + 1j * np.random.randn(16))
    >>> meta = sigmf.fromarray(data)
    >>> meta.sample_rate = 1e6                                            # set global fields via attribute
    >>> meta.add_capture(0, metadata={sigmf.FREQUENCY_KEY: 915e6})       # add capture metadata
    >>> meta.add_annotation(0, length=len(data), metadata={sigmf.LABEL_KEY: 'example'})  # add annotation
    >>> tmpdir = Path(tempfile.mkdtemp())
    >>> meta.tofile(tmpdir / 'recording')        # creates recording.sigmf-meta and recording.sigmf-data
    >>> meta.tofile(tmpdir / 'recording.sigmf')  # creates recording.sigmf archive
    """
    # create in-memory data buffer
    data_buffer = io.BytesIO()
    data_buffer.write(data.tobytes())
    data_buffer.seek(0)

    # create sigmffile object with in-memory buffer
    meta = SigMFFile(global_info={keys.DATATYPE_KEY: get_data_type_str(data)})
    meta.set_data_file(data_buffer=data_buffer)
    meta.add_capture(0)

    return meta


def fromarchive(archive_path, dir=None, skip_checksum=False, autoscale=True):
    """Extract an archive and return a SigMFFile, or a SigMFCollection.

    Archives containing a `.sigmf-collection` file return a
    `SigMFCollection` whose streams can be loaded with
    `SigMFCollection.get_SigMFFile`.

    The `dir` parameter is no longer used as this function has been changed to
    access SigMF archives without extracting them.

    Parameters
    ----------
    archive_path: str
        Path to `sigmf-archive` tarball.
    dir: str, optional
        No longer used. Kept for compatibility.
    skip_checksum: bool, default False
        Skip dataset checksum calculation.
    autoscale: bool, default True
        If dataset is in a fixed-point representation, scale samples from (min, max) to (-1.0, 1.0).

    Returns
    -------
    SigMFFile | SigMFCollection
        Instance created from archive.
    """
    from .archivereader import SigMFArchiveReader

    reader = SigMFArchiveReader(archive_path, skip_checksum=skip_checksum, autoscale=autoscale)
    return reader.collection if reader.collection is not None else reader.sigmffile


def fromfile(filename, skip_checksum=False, autoscale=True):
    """
    Read a file as a SigMFFile or SigMFCollection.

    The file can be one of:
    * a SigMF Archive (.sigmf)
    * a SigMF Metadata file (.sigmf-meta)
    * a SigMF Dataset file (.sigmf-data)
    * a SigMF Collection file (.sigmf-collection)
    * a non-SigMF RF recording that can be converted (.wav, .cdif, .xml, etc.)

    Parameters
    ----------
    filename: str | bytes | PathLike
        Path for SigMF Metadata, Dataset, Archive or Collection (with or without extension).
    skip_checksum: bool, default False
        When True will not read entire dataset to calculate hash.
    autoscale: bool, default True
        If dataset is in a fixed-point representation, scale samples from (min, max) to (-1.0, 1.0).

    Returns
    -------
    SigMFFile | SigMFCollection
        A SigMFFile or a SigMFCollection depending on file type.

    Raises
    ------
    SigMFFileError
        If the file cannot be read as any supported format.
    SigMFConversionError
        If auto-detection conversion fails.
    """
    file_path = Path(filename)
    fns = get_sigmf_filenames(filename)
    meta_fn = fns["meta_fn"]
    archive_fn = fns["archive_fn"]
    collection_fn = fns["collection_fn"]

    # extract the extension to check file type
    ext = file_path.suffix.lower()

    # group SigMF extensions for cleaner checking
    sigmf_extensions = (SIGMF_METADATA_EXT, SIGMF_DATASET_EXT, SIGMF_COLLECTION_EXT, SIGMF_ARCHIVE_EXT)

    # try compressed SigMF archive (.sigmf.gz, .sigmf.xz, .sigmf.zip)
    for comp_ext in SIGMF_COMPRESSED_EXTS.values():
        if file_path.name.lower().endswith(comp_ext) and Path.is_file(file_path):
            return fromarchive(file_path, skip_checksum=skip_checksum, autoscale=autoscale)

    # try SigMF archive
    if (ext.endswith(SIGMF_ARCHIVE_EXT) or not Path.is_file(meta_fn)) and Path.is_file(archive_fn):
        return fromarchive(archive_fn, skip_checksum=skip_checksum, autoscale=autoscale)

    # try SigMF collection
    if (ext.endswith(SIGMF_COLLECTION_EXT) or not Path.is_file(meta_fn)) and Path.is_file(collection_fn):
        collection_fp = open(collection_fn, "rb")
        bytestream_reader = codecs.getreader("utf-8")
        mdfile_reader = bytestream_reader(collection_fp)
        metadata = json.load(mdfile_reader)
        collection_fp.close()

        dir_path = meta_fn.parent
        return SigMFCollection(metadata=metadata, base_path=dir_path, skip_checksums=skip_checksum)

    # try standard SigMF metadata file
    if Path.is_file(meta_fn):
        meta_fp = open(meta_fn, "rb")
        bytestream_reader = codecs.getreader("utf-8")
        mdfile_reader = bytestream_reader(meta_fp)
        metadata = json.load(mdfile_reader)
        meta_fp.close()

        data_fn = get_dataset_filename_from_metadata(meta_fn, metadata)
        return SigMFFile(metadata=metadata, data_file=data_fn, skip_checksum=skip_checksum, autoscale=autoscale)

    # try auto-detection for non-SigMF files only
    if Path.is_file(file_path) and not ext.endswith(sigmf_extensions):
        if not autoscale:
            # TODO: allow autoscale=False for converters
            warnings.warn("non-SigMF auto-detection conversion only supports autoscale=True; ignoring autoscale=False")

        # lazy imports to avoid circular dependency
        from .convert import detect_converter

        try:
            converter_type = detect_converter(file_path)

            if converter_type == "wav":
                from .convert.wav import wav_to_sigmf

                return wav_to_sigmf(file_path, create_ncd=True)
            elif converter_type == "blue":
                from .convert.blue import blue_to_sigmf

                return blue_to_sigmf(file_path, create_ncd=True)
            elif converter_type == "signalhound":
                from .convert.signalhound import signalhound_to_sigmf

                return signalhound_to_sigmf(file_path, create_ncd=True)
        except SigMFConversionError:
            # unsupported format, fall through to raise SigMFFileError
            pass

    # if file doesn't exist at all or no valid files found, raise original error
    raise SigMFFileError(f"Cannot read {filename} as SigMF or supported non-SigMF format.")


def get_sigmf_filenames(filename: str | Path) -> dict[str, Path]:
    """
    Safely returns a set of SigMF file paths given a file path.

    Parameters
    ----------
    filename : str | Path
        The SigMF filename with any extension.

    Returns
    -------
    dict[str, Path]
        Dictionary with keys 'base_fn', 'data_fn', 'meta_fn', 'archive_fn',
        'collection_fn' and Path values. The directory component of the input
        is preserved; only the extension is normalized. Paths are returned in
        the same form (absolute or relative) as the input.
    """
    stem_path = Path(filename)
    # If the path has a sigmf suffix, remove it. Otherwise do not remove the
    # suffix, because the filename might contain '.' characters which are part
    # of the filename rather than an extension.
    if stem_path.suffix in keys.SIGMF_SUFFIXES:
        with_suffix_path = stem_path
        stem_path = stem_path.with_suffix("")
    else:
        # Add a dummy suffix to prevent the .with_suffix() calls below from
        # overriding part of the filename which is interpreted as a suffix
        with_suffix_path = stem_path.with_name(f"{stem_path.name}{SIGMF_DATASET_EXT}")

    return {
        "base_fn": stem_path,
        "data_fn": with_suffix_path.with_suffix(SIGMF_DATASET_EXT),
        "meta_fn": with_suffix_path.with_suffix(SIGMF_METADATA_EXT),
        "archive_fn": with_suffix_path.with_suffix(SIGMF_ARCHIVE_EXT),
        "collection_fn": with_suffix_path.with_suffix(SIGMF_COLLECTION_EXT),
    }

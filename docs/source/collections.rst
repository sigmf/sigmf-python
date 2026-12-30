===========
Collections
===========

A SigMF Collection groups related Recordings, such as consecutive captures
from the same SDR. A ``.sigmf-collection`` file references the Recordings
without storing samples. A collection archive packages the Collection and its
Recordings in one file.

-----------------------
Save a SigMF Collection
-----------------------

Save 3 consecutive 1-second Recordings from the same device, then create a
Collection from their metadata filenames in time order:

.. code-block:: python

    from datetime import datetime, timedelta, timezone

    import numpy as np
    import sigmf

    sample_rate = 48000
    start = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
    metafiles = []

    for idx in range(3):
        # simulate 1 second of samples from the same SDR
        data = np.full(sample_rate, idx / 4, dtype=np.complex64)
        meta = sigmf.fromarray(data)
        meta.sample_rate = sample_rate
        meta.set_global_field(sigmf.HW_KEY, "Example SDR")
        capture_time = start + timedelta(seconds=idx)
        timestamp = capture_time.strftime("%Y-%m-%dT%H:%M:%SZ")
        meta.add_capture(0, metadata={sigmf.DATETIME_KEY: timestamp})

        name = f"recording-{idx + 1}"
        meta.tofile(name)  # write .sigmf-meta and .sigmf-data
        metafiles.append(f"{name}.sigmf-meta")

    # write the collection file
    collection = sigmf.SigMFCollection(metafiles)
    collection.tofile("example.sigmf-collection")

-----------------------
Read a SigMF Collection
-----------------------

``sigmf.fromfile()`` returns a ``SigMFCollection`` for both collection files and
collection archives. Iteration and indexing select Recordings in stream order.
Each Recording is a ``SigMFFile``; index or slice it to select samples.

Use ``get_stream_names()`` to list the names stored in the Collection. When
you create a Collection from metadata files, the stream names come from the
filenames without the ``.sigmf-meta`` suffix.

.. code-block:: python

    collection = sigmf.fromfile("example.sigmf-collection")
    collection.get_stream_names()  # ['recording-1', 'recording-2', 'recording-3']
    len(collection)  # number of recordings (3)
    collection[0]  # first recording
    collection[:1]  # list containing the first recording
    collection[0][:4]  # first 4 samples in the first recording

    for recording in collection:
        print(len(recording))  # sample count for this recording

    second = collection.get_SigMFFile(stream_name="recording-2")

An archive containing a single Recording and no Collection still loads as a
``SigMFFile``, so indexing and slicing select samples directly.

--------------------
Archive a Collection
--------------------

Give ``tofile()`` an archive extension: ``.sigmf`` for an uncompressed archive,
or ``.sigmf.gz``, ``.sigmf.xz``, or ``.sigmf.zip`` for a compressed archive. The
archive includes a top-level ``.sigmf-collection`` file and the referenced
metadata and dataset files.

.. code-block:: python

    # write the collection and all 3 recordings to one archive
    collection.tofile("example.sigmf")
    # or write a compressed archive
    collection.tofile("example.sigmf.gz")

Once the archive is written, you can open it and write a new archive without the
original loose files:

.. code-block:: python

    archived = sigmf.fromfile("example.sigmf")
    archived.tofile("repacked.sigmf.gz")

.. note::

   Use uncompressed ``.sigmf`` for large Collections. When opened from disk,
   each dataset is memory-mapped, though checksum validation still reads all the
   data by default. Opening a compressed archive loads all its datasets into RAM.

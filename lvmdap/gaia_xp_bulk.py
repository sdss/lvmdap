"""Read only DR4 XP Parquet row groups containing requested Gaia source IDs."""

from functools import lru_cache
from hashlib import sha256
from io import RawIOBase
from pathlib import Path
import re
from urllib.request import Request, urlopen

import numpy as np

from lvmdap.gaia_live import atomic_write

CDN = 'https://gaia-dr4.eu-1.cdn77-storage.com/Gaia/gdr4/Spectroscopy/XpContinuousMeanSpectrum/'
REGION = re.compile(r'^data/region=([0-9ab][0-3]{0,12})/')


def region_code(source_id):
    pixel = int(source_id) // 34359738368
    base, nested = divmod(pixel, 4**12)
    return f'{base:x}' + ''.join(str(nested >> (2*i) & 3) for i in reversed(range(12)))


class RangeFile(RawIOBase):
    """Seekable read-only HTTP range stream for PyArrow."""

    def __init__(self, url, size, timeout):
        self.url = url
        self.size = size
        self.timeout = timeout
        self.offset = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=0):
        self.offset = (0, self.offset, self.size)[whence] + offset
        if self.offset < 0:
            raise OSError('Negative XP file position')
        return self.offset

    def read(self, size=-1):
        available = max(0, self.size - self.offset)
        size = available if size < 0 else min(available, size)
        if not size:
            return b''
        request = Request(self.url, headers={'Range': f'bytes={self.offset}-{self.offset+size-1}'})
        with urlopen(request, timeout=self.timeout) as response:
            if response.status != 206:
                raise OSError('XP CDN did not honor the byte range')
            data = response.read(size+1)
        if len(data) != size:
            raise OSError('Incomplete XP CDN byte range')
        self.offset += size
        return data


@lru_cache(maxsize=1)
def file_index(directory, timeout):
    index = directory/'_data_file_sizes.txt'
    if not index.is_file():
        with urlopen(CDN+index.name, timeout=timeout) as response:
            payload = response.read()
        atomic_write(index, lambda path: path.write_bytes(payload))
    files = {}
    with index.open() as stream:
        for line in stream:
            fields = line.split()
            if len(fields) != 2:
                continue
            name, size = fields
            name = name[2:] if name.startswith('./') else name
            match = REGION.match(name)
            if match and name.endswith('.parquet'):
                files.setdefault(match[1], []).append((name, int(size)))
    return files


def groups_for_ids(metadata, indices, ids):
    """Yield groups whose inclusive source_id range meets the selection."""
    for group in range(metadata.num_row_groups):
        stats = metadata.row_group(group).column(indices).statistics
        if stats is None or not stats.has_min_max:
            raise ValueError('XP Parquet group lacks source_id bounds')
        pos = np.searchsorted(ids, stats.min)
        if pos < len(ids) and ids[pos] <= stats.max:
            yield group


def coefficients(ids, cache, session, timeout):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    directory = Path(cache)/'xp_footers'
    directory.mkdir(exist_ok=True, parents=True)
    file_groups = file_index(directory, timeout)
    by_region = {}
    for source in ids:
        code = region_code(source)
        region = next((code[:n] for n in range(len(code), 0, -1) if code[:n] in file_groups), None)
        if region is not None:
            by_region.setdefault(region, []).append(source)
    parts = []
    for region, selected in by_region.items():
        wanted = np.sort(np.asarray(selected, dtype=np.int64))
        selected_arrow = pa.array(wanted)
        for name, size in file_groups[region]:
            token = sha256(name.encode()).hexdigest()
            footer = directory/(token+'.parquet')
            with RangeFile(CDN+name, size, timeout) as remote:
                if footer.is_file():
                    metadata = pq.read_metadata(footer)
                else:
                    metadata = pq.read_metadata(remote)
                    atomic_write(footer, metadata.write_metadata_file)
                column = metadata.schema.names.index('source_id')
                for group in groups_for_ids(metadata, column, wanted):
                    # The directory is shared by the workers of one prefetch.
                    local = Path(session)/f'{token}-{group}.parquet'
                    if not local.is_file():
                        part = pq.ParquetFile(remote, metadata=metadata).read_row_group(group)
                        atomic_write(local, lambda path: pq.write_table(part, path))
                    else:
                        part = pq.read_table(local)
                    part = part.filter(pc.is_in(part['source_id'], value_set=selected_arrow))
                    if len(part):
                        parts.append(part)
    if not parts:
        return []
    return pa.concat_tables(parts).to_pandas()

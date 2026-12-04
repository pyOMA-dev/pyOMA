"""
Convert a Gantner Instruments UDBF binary file (.dat, as written by the
Q.station controller) to a pyOMA-loadable .npz file.

Adapted from gantner_reader.py in pyOMA-dev/pyoma-monitoring. Uses only the
standard library and numpy; bz2-compressed files (.dat.bz2) are opened
transparently.

Edit the constants below, then run this script directly. The output .npz
uses the same key schema as PreProcessSignals.save_state() and can be
loaded directly via PreProcessSignals.load_state(), including from the
GUI's "Import Signals" action. For batch conversion, import convert()
from this module instead.
"""
import bz2
import datetime
import struct

import numpy as np

INPUT_FILE = "measurement.dat"   # .dat or .dat.bz2
OUTPUT_FILE = "measurement.npz"
SETUP_NAME = "Setup 1"

# UDBF data-type code -> numpy type (without byte-order prefix)
UDBF_DTYPES = {
    2: 'i1',    # SignedInt8
    3: 'u1',    # UnSignedInt8
    4: 'i2',    # SignedInt16
    5: 'u2',    # UnSignedInt16
    6: 'i4',    # SignedInt32
    7: 'u4',    # UnSignedInt32
    8: 'f4',    # Float
    12: 'f8',   # Double
    13: 'i8',   # SignedInt64
    14: 'u8',   # UnSignedInt64
}


def udbf_dtype(code, byteorder):
    if code not in UDBF_DTYPES:
        raise ValueError(f"Unsupported UDBF data type code {code}")
    return np.dtype(byteorder + UDBF_DTYPES[code])


def read_udbf(fd):
    """Parse a UDBF stream; return (names, units, start_time, sampling_rate, signals).

    signals has shape (n_samples, n_channels) and excludes the time column.
    start_time is a naive datetime in the logger's clock (UTC on a synced
    Q.station).
    """
    def unpack(fmt):
        fmt = byteorder + fmt
        return struct.unpack(fmt, fd.read(struct.calcsize(fmt)))[0]

    def read_string(encoding):
        length = unpack('h')
        return fd.read(length)[:-1].decode(encoding)   # strip null terminator

    byteorder = '>' if struct.unpack('B', fd.read(1))[0] else '<'
    version = unpack('h')
    if version < 106:
        raise ValueError(f"UDBF version {version} not supported (need >= 106)")

    read_string('cp1252')                    # vendor
    unpack('B')                              # with checksum
    fd.read(unpack('h'))                     # module additional data

    start_time_to_day_factor = unpack('d')
    time_dtype = udbf_dtype(unpack('h'), byteorder)
    time_to_second_factor = unpack('d')
    start_time_ole = unpack('d')
    sampling_rate = unpack('d')
    n_vars = unpack('h')

    names, units, dtypes = [], [], []
    for _ in range(n_vars):
        names.append(read_string('cp1252'))
        direction = unpack('h')
        if direction != 0:
            raise ValueError(f"Channel {names[-1]!r}: only output variables "
                             f"(direction 0) are supported, got {direction}")
        dtypes.append(udbf_dtype(unpack('h'), byteorder))
        unpack('h')                          # field length
        unpack('h')                          # precision
        units.append(read_string('cp1252'))
        fd.read(unpack('h'))                 # additional data

    # header is padded with '*' up to the start of the data block
    while True:
        char = fd.read(1)
        if char != b'*':
            data = char + fd.read()
            break

    row_dtype = np.dtype([('time', time_dtype)]
                         + [(f'c{i}', dt) for i, dt in enumerate(dtypes)])
    n_rows = len(data) // row_dtype.itemsize
    if n_rows == 0:
        raise ValueError("File contains no data rows")
    rows = np.frombuffer(data, dtype=row_dtype, count=n_rows)
    signals = np.column_stack([rows[f'c{i}'].astype(np.float64)
                               for i in range(n_vars)])

    # StartTime is an OLE date (days since 1899-12-30), offset by the first time stamp
    first_offset = float(rows['time'][0]) * time_to_second_factor
    start_time = (datetime.datetime(1899, 12, 30)
                  + datetime.timedelta(days=start_time_ole * start_time_to_day_factor,
                                       seconds=first_offset))

    return names, units, start_time, sampling_rate, signals


def convert(input_file, output_file, setup_name):
    """Convert one UDBF file to a pyOMA .npz; return the read_udbf() tuple."""
    # ── Read the file ────────────────────────────────────────────────────────
    input_file = str(input_file)
    opener = bz2.open if input_file.endswith('.bz2') else open
    with opener(input_file, 'rb') as fd:
        channel_headers, units, start_time, sampling_rate, signals = read_udbf(fd)

    # ── Write a pyOMA-loadable .npz ──────────────────────────────────────────
    out_dict = {
        'self.signals': signals,
        'self.sampling_rate': sampling_rate,
        'self.ref_channels': None,
        'self.accel_channels': None,
        'self.velo_channels': None,
        'self.disp_channels': None,
        'self.setup_name': setup_name,
        'self.channel_headers': channel_headers,
        'self.start_time': start_time,
        'self.chan_dofs': [],
    }
    np.savez_compressed(output_file, **out_dict)
    return channel_headers, units, start_time, sampling_rate, signals


if __name__ == '__main__':
    convert(INPUT_FILE, OUTPUT_FILE, SETUP_NAME)
    print(f"Wrote {OUTPUT_FILE}")

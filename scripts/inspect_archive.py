"""Inspect the public archive index without downloading all waveforms."""
import json
import struct
from pathlib import Path
from collections import Counter

root = Path(__file__).resolve().parents[1]
data = (root / 'data/zip_central.bin').read_bytes()
p = 0
rows = []
while data[p:p+4] == b'PK\x01\x02':
    fields = struct.unpack_from('<4s6H3I5H2I', data, p)
    name_n, extra_n, comment_n = fields[10:13]
    name = data[p+46:p+46+name_n].decode('utf-8')
    rows.append(dict(name=name, method=fields[4], crc=fields[7], compressed=fields[8],
                     size=fields[9], offset=fields[16]))
    p += 46 + name_n + extra_n + comment_n
(root / 'derived/archive_index.json').write_text(json.dumps(rows, indent=2))
print('Entries:', len(rows), 'Expanded bytes:', sum(r['size'] for r in rows))
print('Folders:', Counter('/'.join(r['name'].split('/')[:-1]) for r in rows))
print('First entries:', json.dumps(rows[:15], indent=2))
print('Metadata candidates:', [r['name'] for r in rows if r['size'] < 200000][:80])

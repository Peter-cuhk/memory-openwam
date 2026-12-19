"""Header check for safetensors files (ENOSPC can leave full-size but empty/sparse files): check_safetensors.py <paths...>"""
import json, os, struct, sys
bad = 0
for p in sys.argv[1:]:
    try:
        with open(p, 'rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]
            if n <= 0 or n > 100_000_000: raise ValueError(f'header length {n}')
            json.loads(f.read(n))
        st = os.stat(p); alloc = st.st_blocks * 512
        print(f'OK   {p} ({st.st_size/1e9:.1f} GB, allocated {alloc/1e9:.1f} GB)')
    except Exception as e:
        bad += 1; print(f'BAD  {p}: {e}')
sys.exit(1 if bad else 0)

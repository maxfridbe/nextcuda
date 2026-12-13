#!/bin/bash
# traces.sh OUT DEST: every text's route.u8 [tokens][63][8] as DEST/trace-<name>.u16 (little-endian u16, for ergo-store)
for d in "$1"/*/; do n=$(basename "$d"); [ -f "$d/route.u8" ] || continue
  python3 -c 'import sys; b=open(sys.argv[1],"rb").read(); o=bytearray(2*len(b)); o[::2]=b; open(sys.argv[2],"wb").write(o); print(sys.argv[2], len(b)//504, "tokens")' "$d/route.u8" "$2/trace-$n.u16"; done

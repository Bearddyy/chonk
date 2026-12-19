import sys,re
rows=[]
for l in sys.stdin:
  m=re.search(r"wall=([\d.]+).*?(gpu read|npu r\+w) ([\d.]+)",l)
  if m: rows.append((float(m.group(1)),m.group(2),float(m.group(3))))
rows.sort(); t0=rows[0][0]
for w,k,v in rows: print(f"{w-t0:6.2f} {k:9s} {v:6.1f}")

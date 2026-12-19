#!/bin/sh
# PMC counters for the decode indexer score pass (gemv_bench --idx T 524000).
B=$(find /work/build/nc -name nemochonk_gemv_bench -type f | head -1)
rm -rf /work/build/pmci; mkdir -p /work/build/pmci
for set in "SQ_WAVE_CYCLES SQ_BUSY_CYCLES SQ_WAIT_INST_ANY SQ_INST_CYCLES_VALU SQ_WAIT_CNT_VMVS SQ_LEVEL_WAVES" "TCP_REQ TCP_REQ_MISS GL2C_HIT GL2C_MISS TCP_PENDING_STALL_CYCLES TA_BUSY_avr"; do
  n=$(echo $set | cut -c1-12)
  rocprofv3 --pmc $set --output-format csv -d /work/build/pmci/$n -o run -- $B --idx ${1:-1} 524000 >/dev/null 2>&1
done
python3 - <<'PY'
import csv,glob,collections
agg=collections.defaultdict(lambda: collections.defaultdict(float)); cnt=collections.Counter()
for f in glob.glob('/work/build/pmci/**/*counter_collection.csv',recursive=True):
  for r in csv.DictReader(open(f)):
    k=r['Kernel_Name']
    if 'IdxPassKernel' not in k: continue
    agg[k][r['Counter_Name']]+=float(r['Counter_Value'])
for k,v in agg.items():
  print(k[:80]); [print(f"  {c:28s} {x:16.0f}") for c,x in sorted(v.items())]
PY

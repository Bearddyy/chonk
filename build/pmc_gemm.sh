#!/bin/sh
# PMC counters for the prefill GEMMs (gemv_bench --gemm 4096): per kernel, summed over calls.
B=$(find /work/build/nc -name nemochonk_gemv_bench -type f | head -1)
rm -rf /work/build/pmcg; mkdir -p /work/build/pmcg
for set in "SQ_WAVE_CYCLES SQ_BUSY_CYCLES SQ_WAIT_INST_ANY SQ_INST_CYCLES_VALU SQ_WAIT_CNT_VMVS SQ_WAIT_BARRIER" "SQ_INSTS_VALU SQ_INSTS_LDS SQ_INST_CYCLES_LDS SQ_WAIT_INST_LDS SQ_INSTS_VMEM SQ_INSTS_SALU"; do
  n=$(echo $set | cut -c1-12)
  rocprofv3 --pmc $set --output-format csv -d /work/build/pmcg/$n -o run -- $B --gemm 4096 0 --iters 3 >/dev/null 2>&1
done
python3 - <<'PY'
import csv,glob,collections,re
agg=collections.defaultdict(lambda: collections.defaultdict(float))
for f in glob.glob('/work/build/pmcg/**/*counter_collection.csv',recursive=True):
  for r in csv.DictReader(open(f)):
    k=r['Kernel_Name']
    if 'TileGemmKernel' not in k: continue
    k=re.sub(r'\(GemmArgs.*','',k).replace('void ','').replace('nemochonk::gpu::','').replace('(anonymous namespace)::','')
    agg[k][r['Counter_Name']]+=float(r['Counter_Value'])
for k,v in agg.items():
  w=v.get('SQ_WAVE_CYCLES',1)
  print(k[:70]); print('  '+'  '.join(f"{c.replace('SQ_','')}={x/w:.2f}" if c.startswith('SQ_WAIT') or 'CYCLES' in c else f"{c.replace('SQ_','')}={x:.3g}" for c,x in sorted(v.items())))
PY

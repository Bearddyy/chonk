#!/bin/sh
# mm.sh DTIN DTOUT M K N m k n [cols]
cd /home/dan/repos/chonk/build/npu
./run.sh ". /w/env.sh; cd /w/src/mlir-aie/programming_examples/basic/matrix_multiplication/whole_array && python3 whole_array.py --dev npu2 --dtype_in $1 --dtype_out $2 -M $3 -K $4 -N $5 -m $6 -k $7 -n $8 --n-aie-cols ${9:-8} ${MMX} -w 2 -i 10 2>&1 | grep -v aiecc | tail -${TAILN:-12}"

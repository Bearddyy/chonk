. /w/venv/bin/activate
export XILINX_XRT=/usr
export PEANO_INSTALL_DIR=$(pip show llvm-aie 2>/dev/null | awk '/^Location:/ {print $2 "/llvm-aie"}')
export MLIR_AIE_INSTALL_DIR=$(pip show mlir_aie 2>/dev/null | awk '/^Location:/ {print $2 "/mlir_aie"}')
export PATH=$MLIR_AIE_INSTALL_DIR/bin:$PEANO_INSTALL_DIR/bin:$PATH
export NPU2=1
export HOME=/w/home; mkdir -p $HOME

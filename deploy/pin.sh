#!/bin/sh
# Copy the current build to dist/gufo (the service runs this copy, so rebuilding does not change a running service).
set -e
cd /home/dan/repos/chonk
mkdir -p dist
cp build/nc/gufo dist/gufo.new && mv dist/gufo.new dist/gufo
git rev-parse --short HEAD > dist/COMMIT
echo "pinned $(cat dist/COMMIT)"

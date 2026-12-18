#!/bin/sh
# Serve NemoChonk (gufo with the nemochonk extension) on 127.0.0.1:${PORT:-8095}, OpenAI-compatible API.
# Runs in the foreground; stop with Ctrl-C or `podman stop nemochonk`.
#   dist/gufo  pinned copy of the built binary (deploy/pin.sh); its libraries come from the chonk-nix volume
#   weights/   the checkpoint, read-only; MXFP8/Q8/MXFP4 conversion happens at load (~1-2 min)
# The container listens on 0.0.0.0:8080 inside its own network namespace; the host side is bound to 127.0.0.1 only.
exec podman run --rm --replace --name nemochonk \
  --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1 \
  -p 127.0.0.1:${PORT:-8095}:8080 \
  -v chonk-nix:/nix:ro \
  -v /home/dan/repos/chonk/dist:/dist:ro \
  -v /home/dan/repos/chonk/weights:/weights:ro \
  docker.io/nixos/nix:latest \
  /dist/gufo serve llm -m /weights -i 0.0.0.0 -p 8080 -c ${CONTEXT:-1048576} -j 1 "$@"

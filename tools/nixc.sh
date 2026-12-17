#!/bin/sh
# Run a command in a rootless Nix container with a persistent /nix volume (chonk-nix) and the chonk tree at /work.
exec podman run --rm -i \
  -v chonk-nix:/nix -v /home/dan/repos/chonk:/work \
  --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1 \
  -e NIX_CONFIG="experimental-features = nix-command flakes
extra-substituters = https://gufo.cachix.org
extra-trusted-public-keys = gufo.cachix.org-1:rfZe3n4lHINgyoACKzs5EthIZmBNvEyCCtufUpth0PE=
max-jobs = auto
accept-flake-config = false" \
  docker.io/nixos/nix:latest sh -c 'git config --global safe.directory "*"; '"$*"

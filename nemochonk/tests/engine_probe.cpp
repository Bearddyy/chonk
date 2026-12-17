// Runs the GPU engine on token ids, greedy-generates, and optionally dumps every block for comparison with the
// CPU reference (ref/compare_dumps.py).
// Usage: nemochonk_probe <model_dir> --tokens 1,2,3 [--gen N] [--dump DIR] [--gdp-bf16] [--head-bf16] [--ctx N]
//        [--prefill-chunk N] [--logits FILE]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "engine.hpp"

using namespace nemochonk;

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s model_dir --tokens ids [--gen N] [--dump DIR]\n", argv[0]);
    return 2;
  }
  std::string dir = argv[1], dump_dir, logits_file;
  std::vector<std::int32_t> tokens;
  int gen = 0, ctx = 8192;
  std::size_t prefill_chunk = 8;
  LoadOptions opt;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
    if (a == "--tokens") {
      std::stringstream ss(next());
      std::string t;
      while (std::getline(ss, t, ',')) tokens.push_back(std::stoi(t));
    } else if (a == "--tokens-file") {
      std::ifstream f(next());
      std::string t;
      while (std::getline(f, t, ',')) tokens.push_back(std::stoi(t));
    } else if (a == "--prefill-chunk") {
      prefill_chunk = static_cast<std::size_t>(std::stoul(next()));
    } else if (a == "--gen") {
      gen = std::stoi(next());
    } else if (a == "--dump") {
      dump_dir = next();
    } else if (a == "--ctx") {
      ctx = std::stoi(next());
    } else if (a == "--logits") {
      logits_file = next();
    } else if (a == "--gdp-bf16") {
      opt.gdp_bf16 = true;
    } else if (a == "--head-bf16") {
      opt.head_bf16 = true;
    } else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  try {
    Engine e(dir, opt);
    auto s = e.NewSession(ctx);
    int pos = 0;
    auto dumper = [&](const BlockDump& d) {
      if (dump_dir.empty()) return;
      char name[64];
      std::snprintf(name, sizeof(name), "/blk%02d_pos%d.bin", d.block, pos);
      std::ofstream f(dump_dir + name, std::ios::binary);
      const std::int32_t hdr[4] = {static_cast<std::int32_t>(d.mixer_out.size() / e.Cfg().dim), e.Cfg().dim,
                                   e.Cfg().streams, static_cast<std::int32_t>(d.moe_ids.size())};
      f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
      f.write(reinterpret_cast<const char*>(d.mixer_out.data()), d.mixer_out.size() * 2);
      f.write(reinterpret_cast<const char*>(d.streams.data()), d.streams.size() * 2);
      f.write(reinterpret_cast<const char*>(d.moe_ids.data()), d.moe_ids.size() * 4);
    };
    std::vector<float> logits;
    std::vector<std::int32_t> out;
    auto t0 = std::chrono::steady_clock::now();
    // Prefill in chunks (default 8, the GEMV path; larger chunks run the prefill GEMMs).
    for (std::size_t i = 0; i < tokens.size(); i += prefill_chunk) {
      std::vector<std::int32_t> chunk(tokens.begin() + i,
                                      tokens.begin() + std::min(tokens.size(), i + prefill_chunk));
      pos = static_cast<int>(i);
      e.Forward(*s, chunk, i + prefill_chunk >= tokens.size() ? &logits : nullptr, dumper);
    }
    auto t1 = std::chrono::steady_clock::now();
    const double pf = std::chrono::duration<double>(t1 - t0).count();
    std::fprintf(stderr, "prefill %zu tokens: %.3f s (%.1f tok/s)\n", tokens.size(), pf, tokens.size() / pf);
    if (!logits_file.empty()) {
      std::ofstream f(logits_file, std::ios::binary);
      f.write(reinterpret_cast<const char*>(logits.data()), logits.size() * 4);
    }
    for (int g = 0; g < gen; ++g) {
      const std::int32_t next = e.Greedy(logits);
      out.push_back(next);
      if (next == 2) break;
      pos = s->pos;
      e.Forward(*s, {next}, &logits, dumper);
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    if (gen) std::fprintf(stderr, "decode %zu tokens: %.3f s (%.2f tok/s)\n", out.size(), dt, out.size() / dt);
    std::printf("{\"gen\": [");
    for (std::size_t i = 0; i < out.size(); ++i) std::printf("%s%d", i ? ", " : "", out[i]);
    std::printf("]}\n");
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "error: %s\n", ex.what());
    return 1;
  }
  return 0;
}

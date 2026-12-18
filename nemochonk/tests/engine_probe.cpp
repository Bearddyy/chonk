// Runs the GPU engine on token ids, greedy-generates, and optionally dumps every block for comparison with the
// CPU reference (ref/compare_dumps.py).
// Usage: nemochonk_probe <model_dir> --tokens 1,2,3 [--gen N] [--dump DIR] [--gdp-bf16] [--head-bf16] [--ctx N]
//        [--prefill-chunk N] [--logits FILE]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "engine.hpp"
#include "tekken.hpp"

using namespace nemochonk;

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s model_dir --tokens ids [--gen N] [--dump DIR]\n", argv[0]);
    return 2;
  }
  std::string dir = argv[1], dump_dir, logits_file, teacher_file;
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
    } else if (a == "--text-file") {
      // BOS + the file's text as plain tekken tokens.
      std::ifstream f(next());
      const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
      std::string err;
      auto tok = nemochonk::Tekken::Load(dir + "/tekken.json", &err);
      if (!tok) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 2;
      }
      tokens = {1};
      for (const auto id : tok->Encode(text)) tokens.push_back(static_cast<std::int32_t>(id));
    } else if (a == "--save-tokens") {
      std::ofstream f(next());
      for (std::size_t j = 0; j < tokens.size(); ++j) f << (j ? "," : "") << tokens[j];
    } else if (a == "--max-tokens") {
      const auto n = static_cast<std::size_t>(std::stoul(next()));
      if (tokens.size() > n) tokens.resize(n);
    } else if (a == "--teacher") {
      teacher_file = next();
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
    if (!teacher_file.empty()) {
      // Teacher forcing on the decode path: the f16 logits after every token, [tokens][vocab].
      std::ofstream f(teacher_file, std::ios::binary);
      std::vector<float> lg;
      std::vector<_Float16> h(e.Cfg().vocab);
      const auto t0 = std::chrono::steady_clock::now();
      for (const auto t : tokens) {
        e.Forward(*s, std::vector<std::int32_t>{t}, &lg);
        for (std::size_t i = 0; i < h.size(); ++i) h[i] = static_cast<_Float16>(lg[i]);
        f.write(reinterpret_cast<const char*>(h.data()), h.size() * 2);
      }
      const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::fprintf(stderr, "teacher %zu tokens: %.1f s (%.2f tok/s)\n", tokens.size(), dt, tokens.size() / dt);
      return 0;
    }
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

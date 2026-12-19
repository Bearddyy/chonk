// Runs the GPU engine on token ids, greedy-generates, and optionally dumps every block for comparison with the
// CPU reference (ref/compare_dumps.py).
// Usage: nemochonk_probe <model_dir> --tokens 1,2,3 [--gen N] [--dump DIR] [--gdp-bf16] [--head-bf16] [--ctx N]
//        [--prefill-chunk N] [--logits FILE] [--mtp DRAFTS] [--no-mtp]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include <gufo/ext/prompt_lookup.hpp>

#include "engine.hpp"
#include "tekken.hpp"
#include "vision_prep.hpp"

using namespace nemochonk;

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s model_dir --tokens ids [--gen N] [--dump DIR]\n", argv[0]);
    return 2;
  }
  std::string dir = argv[1], dump_dir, logits_file, teacher_file;
  int mtp = 0;
  int lookup = 0;
  double screen = std::numeric_limits<double>::quiet_NaN();  // --screen MARGIN: exact LM-head screening in verify  // with --mtp: copy up to this many tokens from earlier context (prompt lookup) instead of drafting
  std::size_t first_chunk = 0;  // prefill this many tokens first, then the rest in --prefill-chunk pieces  // greedy speculative decode with this many MTP drafts per step
  std::vector<std::int32_t> tokens;
  // --vision DIR: encode DIR/pixels.f32 ([3][H][W], size in DIR/size.txt "W H") and write DIR/gpu_embeds.bf16.
  std::string vision_dir;
  std::vector<std::string> batch_texts;  // --batch-texts a.txt:b.txt:...: batched MTP decode of these prompts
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
    } else if (a == "--batch-texts") {
      std::stringstream ss(next());
      std::string f;
      while (std::getline(ss, f, ':')) batch_texts.push_back(f);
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
    } else if (a == "--mtp") {
      mtp = std::stoi(next());
    } else if (a == "--screen") {
      screen = std::stod(next());
    } else if (a == "--lookup") {
      lookup = std::stoi(next());
    } else if (a == "--first-chunk") {
      first_chunk = std::stoul(next());
    } else if (a == "--no-mtp") {
      opt.mtp = false;
    } else if (a == "--head-bf16") {
      opt.head_bf16 = true;
    } else if (a == "--prep-image") {
      // --prep-image FILE DIR: preprocess like mistral-common, write DIR/pixels.f32, DIR/size.txt, exit.
      const std::string file = next(), out = next();
      std::ifstream f(file, std::ios::binary);
      const std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
      const auto p = nemochonk::PrepareImage(bytes, nemochonk::ImageGeometry{});
      std::ofstream(out + "/size.txt") << p.width << " " << p.height << "\n";
      std::ofstream(out + "/pixels.f32", std::ios::binary)
          .write(reinterpret_cast<const char*>(p.pixels.data()), p.pixels.size() * 4);
      std::printf("prep %s: %dx%d cells %dx%d tokens %d\n", file.c_str(), p.width, p.height, p.cols, p.rows,
                  p.TokenCount());
      return 0;
    } else if (a == "--vision") {
      vision_dir = next();
    } else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  try {
    Engine e(dir, opt);
    if (!vision_dir.empty()) {
      int w = 0, h = 0;
      std::ifstream(vision_dir + "/size.txt") >> w >> h;
      std::vector<float> px(static_cast<std::size_t>(3) * w * h);
      std::ifstream(vision_dir + "/pixels.f32", std::ios::binary).read(reinterpret_cast<char*>(px.data()), px.size() * 4);
      std::vector<std::uint16_t> rows;
      for (int rep = 0; rep < 3; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        rows = e.EncodeImage(px.data(), w, h);
        std::fprintf(stderr, "vision %dx%d: %zu rows in %.1f ms\n", w, h, rows.size() / e.Cfg().dim,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      }
      std::ofstream(vision_dir + "/gpu_embeds.bf16", std::ios::binary)
          .write(reinterpret_cast<const char*>(rows.data()), rows.size() * 2);
      if (tokens.empty()) return 0;
    }
    if (!batch_texts.empty()) {
      // Greedy MTP decode of each prompt alone (reference), then of all together (Engine::VerifyBatch): same
      // tokens expected; throughput of both.
      auto tok = nemochonk::Tekken::Load(dir + "/tekken.json", nullptr);
      const int N = static_cast<int>(batch_texts.size());
      std::vector<std::vector<std::int32_t>> prompts(N);
      for (int i = 0; i < N; ++i) {
        std::ifstream f(batch_texts[i]);
        const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        prompts[i] = {1};
        for (const auto id : tok->Encode(text)) prompts[i].push_back(static_cast<std::int32_t>(id));
      }
      const std::size_t V = e.Cfg().vocab;
      static const float conf = [] {
        const char* v = std::getenv("NEMOCHONK_MTP_CONF");
        return v ? std::strtof(v, nullptr) : nemochonk::kDefaultMtpConf;
      }();
      struct Lane {
        std::unique_ptr<Session> s;
        std::vector<float> logits;
        nemochonk::HostFloats vl;
        std::vector<std::int32_t> out;
        std::int32_t cand[Engine::kMaxVerify];
        int m = 0, n = 0;
        float pr[Engine::kMaxVerify];
        bool done = false;
      };
      std::size_t draft_total = 0, draft_diff = 0;
      auto run = [&](std::vector<int> ids, bool together) {
        std::vector<Lane> L(ids.size());
        for (std::size_t j = 0; j < ids.size(); ++j) {
          L[j].s = e.NewSession(ctx);
          L[j].logits.resize(V);
          L[j].vl.resize(Engine::kMaxVerify * V);
          e.Prefill(*L[j].s, prompts[ids[j]], L[j].logits.data());
        }
        std::size_t rows = 0, steps = 0;
        double td = 0, tv = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
          const auto d0 = std::chrono::steady_clock::now();
          std::vector<Lane*> act;
          for (auto& l : L) {
            if (l.done) continue;
            const std::int32_t t = e.Greedy(l.logits);
            l.out.push_back(t);
            const int n = std::min({mtp, gen - static_cast<int>(l.out.size()), l.s->capacity - l.s->pos - 1});
            if (t == 2 || n < 1) {
              l.done = true;
              continue;
            }
            l.cand[0] = t;
            l.n = n;
            act.push_back(&l);
          }
          if (act.empty()) break;
          // Drafts: one Engine::DraftBatch for all lanes when batched (BATCH_SERIAL_DRAFTS: per lane);
          // BATCH_DRAFT_CHECK: also per lane, counting drafts that differ.
          static const bool serial_drafts = std::getenv("BATCH_SERIAL_DRAFTS") != nullptr;
          static const bool check = std::getenv("BATCH_DRAFT_CHECK") != nullptr;
          if (together && act.size() > 1 && !serial_drafts) {
            std::vector<Engine::DraftItem> di;
            for (auto* l : act) di.push_back({l->s.get(), l->cand[0], l->n, l->cand + 1, l->pr});
            // BATCH_DRAFT_ALL: every lane drafts its full count (no early stop or row budget).
            static const bool all = std::getenv("BATCH_DRAFT_ALL") != nullptr;
            if (all) e.DraftBatch(di);
            else e.DraftBatch(di, conf, Engine::kMaxBatchRows - static_cast<int>(act.size()));
            if (check)
              for (auto* l : act) {
                std::int32_t c2[Engine::kMaxVerify];
                float p2[Engine::kMaxVerify];
                e.Draft(*l->s, l->cand[0], l->n, c2, {}, p2);
                for (int k = 0; k < l->n && l->pr[k] != 0.0f; ++k) {  // probability 0: not drafted
                  ++draft_total;
                  if (c2[k] != l->cand[k + 1] || p2[k] != l->pr[k]) ++draft_diff;
                }
              }
          } else {
            for (auto* l : act) e.Draft(*l->s, l->cand[0], l->n, l->cand + 1, {}, l->pr);
          }
          for (auto* l : act) l->m = Engine::DraftsToVerify(l->pr, l->n, conf);
          int R = 0;
          for (auto* l : act) R += l->m + 1;
          while (act.size() > 1 && R > Engine::kMaxBatchRows) {
            Lane* lg = *std::max_element(act.begin(), act.end(), [](Lane* a, Lane* b) { return a->m < b->m; });
            if (!lg->m) break;
            --lg->m, --R;
          }
          const auto v0 = std::chrono::steady_clock::now();
          td += std::chrono::duration<double>(v0 - d0).count();
          if (together && act.size() > 1) {
            std::vector<Engine::VerifyItem> items;
            for (auto* l : act) items.push_back({l->s.get(), {l->cand, static_cast<std::size_t>(l->m + 1)}, l->vl.data()});
            e.VerifyBatch(items, screen);
          } else {
            for (auto* l : act) e.Verify(*l->s, {l->cand, static_cast<std::size_t>(l->m + 1)}, l->vl.data(), screen);
          }
          rows += R;
          ++steps;
          tv += std::chrono::duration<double>(std::chrono::steady_clock::now() - v0).count();
          for (auto* l : act) {
            int acc = 0;
            for (int k = 0; k < l->m; ++k) {
              const float* row = l->vl.data() + k * V;
              if (static_cast<std::int32_t>(std::max_element(row, row + V) - row) != l->cand[k + 1]) break;
              l->out.push_back(l->cand[k + 1]);
              ++acc;
              if (l->cand[k + 1] == 2) break;
            }
            e.Commit(*l->s, acc + 1);
            l->logits.assign(l->vl.begin() + acc * V, l->vl.begin() + (acc + 1) * V);
            if (static_cast<int>(l->out.size()) >= gen || l->out.back() == 2) l->done = true;
          }
        }
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::size_t total = 0;
        for (auto& l : L) total += l.out.size();
        std::fprintf(stderr, "%s x%zu: %zu tokens in %.2f s = %.1f tok/s (%zu steps, %.1f rows/step, %.1f ms/step: draft %.1f verify %.1f)\n",
                     together ? "batched" : "serial", ids.size(), total, dt, total / dt, steps,
                     static_cast<double>(rows) / std::max<std::size_t>(steps, 1), 1e3 * dt / std::max<std::size_t>(steps, 1),
                     1e3 * td / std::max<std::size_t>(steps, 1), 1e3 * tv / std::max<std::size_t>(steps, 1));
        std::vector<std::vector<std::int32_t>> outs;
        for (auto& l : L) outs.push_back(l.out);
        return outs;
      };
      std::vector<std::vector<std::int32_t>> ref(N);
      if (!std::getenv("BATCH_NO_REF"))
        for (int i = 0; i < N; ++i) ref[i] = run({i}, false)[0];
      std::vector<int> all(N);
      for (int i = 0; i < N; ++i) all[i] = i;
      const auto got = run(all, true);
      int bad = 0;
      for (int i = 0; i < N && !std::getenv("BATCH_NO_REF"); ++i) {
        std::size_t k = 0;
        while (k < ref[i].size() && k < got[i].size() && ref[i][k] == got[i][k]) ++k;
        const bool same = ref[i] == got[i];
        bad += !same;
        std::fprintf(stderr, "prompt %d (%zu tokens): %s (first difference at %zu of %zu)\n", i, prompts[i].size(),
                     same ? "identical" : "DIFFERENT", k, ref[i].size());
      }
      if (draft_total) std::fprintf(stderr, "draft check: %zu of %zu drafts differ from Draft\n", draft_diff, draft_total);
      std::printf("{\"batch_mismatches\": %d}\n", bad);
      return bad ? 1 : 0;
    }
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
    for (std::size_t i = 0; i < tokens.size();) {
      const std::size_t len = i == 0 && first_chunk ? first_chunk : prefill_chunk;
      std::vector<std::int32_t> chunk(tokens.begin() + i, tokens.begin() + std::min(tokens.size(), i + len));
      pos = static_cast<int>(i);
      if (i + len >= tokens.size()) logits.resize(e.Cfg().vocab);
      e.Forward(*s, std::span<const std::int32_t>(chunk), i + len >= tokens.size() ? logits.data() : nullptr, dumper,
                !dump_dir.empty() ? false : true);
      i += len;
    }
    auto t1 = std::chrono::steady_clock::now();
    const double pf = std::chrono::duration<double>(t1 - t0).count();
    std::fprintf(stderr, "prefill %zu tokens: %.3f s (%.1f tok/s)\n", tokens.size(), pf, tokens.size() / pf);
    if (!logits_file.empty()) {
      std::ofstream f(logits_file, std::ios::binary);
      f.write(reinterpret_cast<const char*>(logits.data()), logits.size() * 4);
    }
    std::size_t rounds = 0, drafted = 0, accepted_total = 0;
    double t_draft = 0, t_verify = 0;
    HostFloats vl;  // page-locked, as the runner's
    gufo::speculative::PromptLookup<std::int32_t> pl;
    std::vector<std::int32_t> hist = tokens;
    pl.BeginRequest();
    std::size_t copy_rounds = 0, copied = 0, copy_kept = 0, screen_kept = 0, screen_rows = 0;
    while (mtp > 0 && static_cast<int>(out.size()) < gen) {
      const std::int32_t t0 = e.Greedy(logits);
      out.push_back(t0);
      hist.push_back(t0);
      if (t0 == 2) break;
      const int n = std::min({mtp, gen - static_cast<int>(out.size()), s->capacity - s->pos - 1});
      const int cap = std::min({lookup, gen - static_cast<int>(out.size()), s->capacity - s->pos - 1});
      if (n < 1) {
        e.Forward(*s, {t0}, &logits);
        continue;
      }
      std::int32_t d[Engine::kMaxVerify];
      std::int32_t cand[Engine::kMaxVerify] = {t0};
      const auto a0 = std::chrono::steady_clock::now();
      float pr[Engine::kMaxVerify];
      int c = 0;
      std::size_t copy_start = 0;
      if (lookup > 0 && pl.Step(static_cast<std::size_t>(s->pos))) {
        pl.Extend(hist);
        const auto mt = pl.Find(hist, {}, gufo::speculative::PromptLookup<std::int32_t>::kMinMatch);
        if (mt.length) {
          const int have = static_cast<int>(std::min<std::size_t>(cap, pl.IndexedTokens() - mt.start));
          while (c < have && hist[mt.start + c] >= 1000) {
            d[c] = hist[mt.start + c];
            ++c;
          }
          copy_start = mt.start;
        }
      }
      static const float conf = [] {
        const char* v = std::getenv("NEMOCHONK_MTP_CONF");
        return v ? std::strtof(v, nullptr) : nemochonk::kDefaultMtpConf;
      }();
      static const bool draft_all = std::getenv("DRAFT_ALL") != nullptr;  // no early stop
      if (c == 0) e.Draft(*s, t0, n, d, {}, pr, draft_all ? 0.0f : conf);
      const auto a1 = std::chrono::steady_clock::now();
      const int m = c ? c : Engine::DraftsToVerify(pr, n, conf);
      for (int k = 0; k < m; ++k) cand[k + 1] = d[k];
      vl.resize(static_cast<std::size_t>(Engine::kMaxVerify) * e.Cfg().vocab);
      e.Verify(*s, std::span<const std::int32_t>(cand, m + 1), vl.data(), screen);
      if (!std::isnan(screen)) screen_kept += e.LastScreenKept(), screen_rows += m + 1;
      t_draft += std::chrono::duration<double>(a1 - a0).count();
      t_verify += std::chrono::duration<double>(std::chrono::steady_clock::now() - a1).count();
      int acc = 0;
      bool eos = false;
      for (int k = 0; k < m; ++k) {
        const float* row = vl.data() + static_cast<std::size_t>(k) * e.Cfg().vocab;
        const auto target = static_cast<std::int32_t>(std::max_element(row, row + e.Cfg().vocab) - row);
        if (target != d[k]) break;
        out.push_back(d[k]);
        hist.push_back(d[k]);
        ++acc;
        if (d[k] == 2) {
          eos = true;
          break;
        }
      }
      e.Commit(*s, acc + 1);
      if (c) {
        pl.Observe(copy_start, static_cast<std::size_t>(c), static_cast<std::size_t>(acc));
        ++copy_rounds;
        copied += c;
        copy_kept += acc;
      }
      logits.assign(vl.begin() + static_cast<std::ptrdiff_t>(acc) * e.Cfg().vocab,
                    vl.begin() + static_cast<std::ptrdiff_t>(acc + 1) * e.Cfg().vocab);
      ++rounds;
      drafted += m;
      accepted_total += acc;
      if (eos) break;
    }
    if (mtp > 0 && rounds)
      std::fprintf(stderr, "mtp: %zu rounds, %zu/%zu drafts accepted (%.1f%%), %.2f tokens/round; draft %.1f ms, "
                   "verify+commit %.1f ms per round\n",
                   rounds, accepted_total, drafted, 100.0 * accepted_total / drafted,
                   static_cast<double>(out.size()) / rounds, 1e3 * t_draft / rounds, 1e3 * t_verify / rounds);
    if (screen_rows)
      std::fprintf(stderr, "screen: %.1f rows rescored exactly per verified row\n",
                   static_cast<double>(screen_kept) / screen_rows);
    if (copy_rounds)
      std::fprintf(stderr, "lookup: %zu copy rounds, %zu/%zu copied tokens kept\n", copy_rounds, copy_kept, copied);
    for (int g = 0; mtp == 0 && g < gen; ++g) {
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

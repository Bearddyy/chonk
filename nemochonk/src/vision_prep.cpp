#include "vision_prep.hpp"

#include <algorithm>
#include <cmath>
#include <gufo/ext/image.hpp>
#include <gufo/ext/sha256.hpp>
#include <stdexcept>
#include <string_view>

namespace nemochonk {
namespace {

constexpr std::string_view kPrepVersion = "nemochonk-pixtral-prep-v1 rgb-over-white inter-area clip-norm";
constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
constexpr float kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};

// Python round(): halves to even.
int RoundHalfEven(double v) {
  const double f = std::floor(v), d = v - f;
  if (d > 0.5) return static_cast<int>(f) + 1;
  if (d < 0.5) return static_cast<int>(f);
  return static_cast<int>(f) + (static_cast<long long>(f) % 2 != 0 ? 1 : 0);
}

struct Alpha {
  int di, si;
  float alpha;
};

// computeResizeAreaTab (OpenCV imgproc/src/resize.cpp).
std::vector<Alpha> AreaTab(int ssize, int dsize, double scale) {
  std::vector<Alpha> tab;
  for (int dx = 0; dx < dsize; ++dx) {
    const double fsx1 = dx * scale, fsx2 = fsx1 + scale;
    const double cell = std::min(scale, ssize - fsx1);
    int sx1 = static_cast<int>(std::ceil(fsx1)), sx2 = static_cast<int>(std::floor(fsx2));
    sx2 = std::min(sx2, ssize - 1);
    sx1 = std::min(sx1, sx2);
    if (sx1 - fsx1 > 1e-3) tab.push_back({dx, sx1 - 1, static_cast<float>((sx1 - fsx1) / cell)});
    for (int sx = sx1; sx < sx2; ++sx) tab.push_back({dx, sx, static_cast<float>(1.0 / cell)});
    if (fsx2 - sx2 > 1e-3)
      tab.push_back({dx, sx2, static_cast<float>(std::min(std::min(fsx2 - sx2, 1.0), cell) / cell)});
  }
  return tab;
}

}  // namespace

std::vector<float> ResizeArea(const float* src, int sw, int sh, int c, int dw, int dh) {
  std::vector<float> dst(static_cast<std::size_t>(dw) * dh * c, 0.0f);
  if (sw == dw && sh == dh) {
    std::copy(src, src + dst.size(), dst.begin());
    return dst;
  }
  const double inv_x = static_cast<double>(dw) / sw, inv_y = static_cast<double>(dh) / sh;
  const double sx_scale = 1.0 / inv_x, sy_scale = 1.0 / inv_y;
  const auto px = [&](int x, int y, int k) { return src[(static_cast<std::size_t>(y) * sw + x) * c + k]; };
  if (sx_scale >= 1 && sy_scale >= 1) {
    const int ix = static_cast<int>(std::lround(sx_scale)), iy = static_cast<int>(std::lround(sy_scale));
    if (std::abs(sx_scale - ix) < 2.220446049250313e-16 && std::abs(sy_scale - iy) < 2.220446049250313e-16) {
      // resizeAreaFast: box average of ix x iy pixels.
      const float area = 1.0f / static_cast<float>(ix * iy);
      for (int y = 0; y < dh; ++y)
        for (int x = 0; x < dw; ++x)
          for (int k = 0; k < c; ++k) {
            float sum = 0.0f;
            for (int yy = 0; yy < iy; ++yy)
              for (int xx = 0; xx < ix; ++xx) sum += px(x * ix + xx, y * iy + yy, k);
            dst[(static_cast<std::size_t>(y) * dw + x) * c + k] = sum * area;
          }
      return dst;
    }
    // resizeArea_: horizontal area sums per source row, accumulated per destination row with the vertical weights.
    const auto xt = AreaTab(sw, dw, sx_scale), yt = AreaTab(sh, dh, sy_scale);
    std::vector<float> buf(static_cast<std::size_t>(dw) * c), sum(static_cast<std::size_t>(dw) * c, 0.0f);
    int prev = yt.empty() ? 0 : yt[0].di;
    auto flush = [&](int dy) {
      std::copy(sum.begin(), sum.end(), dst.begin() + static_cast<std::ptrdiff_t>(dy) * dw * c);
      std::fill(sum.begin(), sum.end(), 0.0f);
    };
    for (const Alpha& ya : yt) {
      if (ya.di != prev) {
        flush(prev);
        prev = ya.di;
      }
      std::fill(buf.begin(), buf.end(), 0.0f);
      for (const Alpha& xa : xt)
        for (int k = 0; k < c; ++k) buf[static_cast<std::size_t>(xa.di) * c + k] += px(xa.si, ya.si, k) * xa.alpha;
      for (std::size_t i = 0; i < buf.size(); ++i) sum[i] += ya.alpha * buf[i];
    }
    flush(prev);
    return dst;
  }
  // Upscaling on an axis: OpenCV's INTER_AREA falls back to a linear kernel with area-style coefficients.
  auto coeffs = [](int ssize, int dsize, double scale, double inv, std::vector<int>* ofs, std::vector<float>* f) {
    ofs->resize(dsize);
    f->resize(dsize);
    for (int d = 0; d < dsize; ++d) {
      int s = static_cast<int>(std::floor(d * scale));
      float fr = static_cast<float>((d + 1) - (s + 1) * inv);
      fr = fr <= 0 ? 0.0f : fr - std::floor(fr);
      if (s < 0) fr = 0, s = 0;
      if (s >= ssize - 1) fr = 0, s = ssize - 1;
      (*ofs)[d] = s;
      (*f)[d] = fr;
    }
  };
  std::vector<int> xo, yo;
  std::vector<float> xf, yf;
  coeffs(sw, dw, sx_scale, inv_x, &xo, &xf);
  coeffs(sh, dh, sy_scale, inv_y, &yo, &yf);
  std::vector<float> r0(static_cast<std::size_t>(dw) * c), r1(r0.size());
  auto hrow = [&](int y, std::vector<float>& out) {
    for (int x = 0; x < dw; ++x)
      for (int k = 0; k < c; ++k) {
        const int s = xo[x], s1 = std::min(s + 1, sw - 1);
        out[static_cast<std::size_t>(x) * c + k] = px(s, y, k) * (1.0f - xf[x]) + px(s1, y, k) * xf[x];
      }
  };
  for (int y = 0; y < dh; ++y) {
    const int s = yo[y], s1 = std::min(s + 1, sh - 1);
    hrow(s, r0);
    hrow(s1, r1);
    for (std::size_t i = 0; i < r0.size(); ++i)
      dst[static_cast<std::size_t>(y) * dw * c + i] = r0[i] * (1.0f - yf[y]) + r1[i] * yf[y];
  }
  return dst;
}

void ImageCells(int width, int height, const ImageGeometry& g, int* cols, int* rows) {
  double w = width, h = height;
  const double ratio = std::max(h / g.max_size, w / g.max_size);
  if (ratio > 1) {
    w = std::max(RoundHalfEven(w / ratio), 1);
    h = std::max(RoundHalfEven(h / ratio), 1);
  }
  const int cell = g.patch * g.merge;
  *cols = (static_cast<int>(w) - 1) / cell + 1;
  *rows = (static_cast<int>(h) - 1) / cell + 1;
}

std::vector<std::int32_t> PreparedImage::Tokens(const ImageGeometry& g) const {
  std::vector<std::int32_t> t;
  t.reserve(static_cast<std::size_t>(TokenCount()));
  for (int r = 0; r < rows; ++r) {
    t.insert(t.end(), static_cast<std::size_t>(cols), g.image_token);
    t.push_back(g.break_token);
  }
  if (!t.empty()) t.back() = g.end_token;
  return t;
}

PreparedImage PrepareRgb(const std::uint8_t* rgb, int width, int height, const ImageGeometry& g) {
  if (width <= 0 || height <= 0) throw std::invalid_argument("image has no pixels");
  PreparedImage p;
  ImageCells(width, height, g, &p.cols, &p.rows);
  const int cell = g.patch * g.merge;
  p.width = p.cols * cell;
  p.height = p.rows * cell;
  std::vector<float> f(static_cast<std::size_t>(width) * height * 3);
  for (std::size_t i = 0; i < f.size(); ++i) f[i] = rgb[i];
  const auto r = ResizeArea(f.data(), width, height, 3, p.width, p.height);
  p.pixels.resize(r.size());
  const std::size_t plane = static_cast<std::size_t>(p.width) * p.height;
  for (std::size_t i = 0; i < plane; ++i)
    for (int k = 0; k < 3; ++k) {
      float v = r[i * 3 + k] / 255.0f;
      v -= kMean[k];
      v /= kStd[k];
      p.pixels[k * plane + i] = v;
    }
  gufo::crypto::Sha256Hasher hash;
  hash.Update({reinterpret_cast<const std::uint8_t*>(kPrepVersion.data()), kPrepVersion.size()});
  const std::int32_t dims[2] = {p.width, p.height};
  hash.Update({reinterpret_cast<const std::uint8_t*>(dims), sizeof(dims)});
  hash.Update({reinterpret_cast<const std::uint8_t*>(p.pixels.data()), p.pixels.size() * 4});
  p.digest = hash.Finish();
  return p;
}

PreparedImage PrepareImage(std::span<const std::uint8_t> bytes, const ImageGeometry& g) {
  const auto img = gufo::core::DecodeImageRgba(bytes);
  // _convert_to_rgb: composite over white (PIL paste with the alpha mask: DIV255 blend), then drop alpha.
  std::vector<std::uint8_t> rgb(static_cast<std::size_t>(img.width) * img.height * 3);
  for (std::size_t i = 0; i < static_cast<std::size_t>(img.width) * img.height; ++i) {
    const unsigned a = img.rgba[i * 4 + 3];
    for (int k = 0; k < 3; ++k) {
      const unsigned v = img.rgba[i * 4 + k];
      if (a == 255) {
        rgb[i * 3 + k] = static_cast<std::uint8_t>(v);
      } else {
        const unsigned t = 255u * (255u - a) + v * a + 128u;
        rgb[i * 3 + k] = static_cast<std::uint8_t>(((t >> 8) + t) >> 8);
      }
    }
  }
  return PrepareRgb(rgb.data(), static_cast<int>(img.width), static_cast<int>(img.height), g);
}

}  // namespace nemochonk

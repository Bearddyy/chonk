// Pixtral image preprocessing as mistral-common's ImageEncoder (tokens/tokenizers/image.py): RGB with transparency
// over white, resized with OpenCV's INTER_AREA to whole 28-pixel cells covering the image (longest side at most
// max_image_size), CLIP mean/std normalization.
#ifndef NEMOCHONK_VISION_PREP_HPP_
#define NEMOCHONK_VISION_PREP_HPP_

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace nemochonk {

struct ImageGeometry {
  int patch = 14, merge = 2, max_size = 1540;
  int image_token = 10, break_token = 12, end_token = 13;
};

struct PreparedImage {
  int width = 0, height = 0;    // processed size: cells * patch * merge
  int cols = 0, rows = 0;       // [IMG] tokens per row, rows
  std::vector<float> pixels;    // [3][height][width], normalized
  std::array<std::uint8_t, 32> digest{};  // SHA-256 of the preprocessing version and the processed pixels
  // ([IMG] * cols + [IMG_BREAK]) * rows with the last token [IMG_END].
  [[nodiscard]] std::vector<std::int32_t> Tokens(const ImageGeometry& g) const;
  [[nodiscard]] int TokenCount() const { return rows * (cols + 1); }
};

// The token grid mistral-common gives a width x height image.
void ImageCells(int width, int height, const ImageGeometry& g, int* cols, int* rows);

// Decodes PNG, JPEG or WebP bytes and preprocesses them. Throws std::invalid_argument for an undecodable image.
PreparedImage PrepareImage(std::span<const std::uint8_t> bytes, const ImageGeometry& g);
// Same from packed RGB8 (tests).
PreparedImage PrepareRgb(const std::uint8_t* rgb, int width, int height, const ImageGeometry& g);

// cv2.resize(src, (dw, dh), interpolation=INTER_AREA) for an f32 image of c interleaved channels.
std::vector<float> ResizeArea(const float* src, int sw, int sh, int c, int dw, int dh);

}  // namespace nemochonk
#endif

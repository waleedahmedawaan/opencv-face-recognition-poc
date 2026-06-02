#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace frsl {

constexpr uint32_t kTemplateMagic = 0x4652534c; // "FRSL"
constexpr uint32_t kTemplateVersion = 1;
constexpr size_t kEmbeddingDimensions = 128;
constexpr size_t kUuidBytes = 37;

struct EyePoint {
    float x = 0.0F;
    float y = 0.0F;
};

struct FaceTemplate {
    std::string uuid;
    std::array<float, kEmbeddingDimensions> embedding{};
    EyePoint left_eye;
    EyePoint right_eye;
    float detection_confidence = 0.0F;
    float face_x = 0.0F;
    float face_y = 0.0F;
    float face_width = 0.0F;
    float face_height = 0.0F;
};

struct TemplateRecord {
    FaceTemplate face_template;
    std::filesystem::path template_path;
    std::filesystem::path metadata_path;
};

void normalize_embedding(std::array<float, kEmbeddingDimensions>& embedding);
float euclidean_distance_01(
    const std::array<float, kEmbeddingDimensions>& lhs,
    const std::array<float, kEmbeddingDimensions>& rhs);

void write_template_file(const std::filesystem::path& path, const FaceTemplate& face_template);
FaceTemplate read_template_file(const std::filesystem::path& path);

void write_metadata_file(
    const std::filesystem::path& path,
    const FaceTemplate& face_template,
    const std::filesystem::path& image_path);

std::vector<TemplateRecord> load_template_directory(const std::filesystem::path& directory);

} // namespace frsl

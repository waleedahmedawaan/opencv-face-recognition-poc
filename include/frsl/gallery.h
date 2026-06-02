#pragma once

#include "frsl/template_io.h"

#include <filesystem>
#include <vector>

namespace frsl {

struct GalleryEntry {
    FaceTemplate face_template;
    std::filesystem::path template_path;
};

void write_gallery(
    const std::filesystem::path& gallery_path,
    const std::vector<TemplateRecord>& records);

std::vector<GalleryEntry> read_gallery(const std::filesystem::path& gallery_path);

void write_manifest(
    const std::filesystem::path& manifest_path,
    const std::vector<TemplateRecord>& records);

} // namespace frsl

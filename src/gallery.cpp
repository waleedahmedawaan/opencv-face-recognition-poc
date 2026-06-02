#include "frsl/gallery.h"

#include <fstream>
#include <stdexcept>

namespace frsl {
namespace {

constexpr uint32_t kGalleryMagic = 0x4652474c; // "FRGL"
constexpr uint32_t kGalleryVersion = 1;

#pragma pack(push, 1)
struct GalleryHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t count;
};
#pragma pack(pop)

void write_json_string(std::ofstream& out, const std::string& value) {
    out << '"';
    for (const char ch : value) {
        if (ch == '\\' || ch == '"') {
            out << '\\' << ch;
        } else if (ch == '\n') {
            out << "\\n";
        } else {
            out << ch;
        }
    }
    out << '"';
}

} // namespace

void write_gallery(
    const std::filesystem::path& gallery_path,
    const std::vector<TemplateRecord>& records) {
    if (!gallery_path.parent_path().empty()) {
        std::filesystem::create_directories(gallery_path.parent_path());
    }

    std::ofstream out(gallery_path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("unable to write gallery: " + gallery_path.string());
    }

    GalleryHeader header{};
    header.magic = kGalleryMagic;
    header.version = kGalleryVersion;
    header.count = static_cast<uint32_t>(records.size());
    out.write(reinterpret_cast<const char*>(&header), sizeof(header));

    for (const auto& record : records) {
        const auto& face_template = record.face_template;
        const uint32_t uuid_size = static_cast<uint32_t>(face_template.uuid.size());
        const std::string template_path = record.template_path.string();
        const uint32_t template_path_size = static_cast<uint32_t>(template_path.size());
        out.write(reinterpret_cast<const char*>(&uuid_size), sizeof(uuid_size));
        out.write(face_template.uuid.data(), static_cast<std::streamsize>(face_template.uuid.size()));
        out.write(reinterpret_cast<const char*>(&template_path_size), sizeof(template_path_size));
        out.write(template_path.data(), static_cast<std::streamsize>(template_path.size()));
        out.write(
            reinterpret_cast<const char*>(face_template.embedding.data()),
            static_cast<std::streamsize>(face_template.embedding.size() * sizeof(float)));
    }

    if (!out) {
        throw std::runtime_error("failed writing gallery: " + gallery_path.string());
    }
}

std::vector<GalleryEntry> read_gallery(const std::filesystem::path& gallery_path) {
    std::ifstream in(gallery_path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("unable to read gallery: " + gallery_path.string());
    }

    GalleryHeader header{};
    in.read(reinterpret_cast<char*>(&header), sizeof(header));
    if (header.magic != kGalleryMagic || header.version != kGalleryVersion) {
        throw std::runtime_error("invalid gallery file: " + gallery_path.string());
    }

    std::vector<GalleryEntry> entries;
    entries.reserve(header.count);

    for (uint32_t i = 0; i < header.count; ++i) {
        uint32_t uuid_size = 0;
        in.read(reinterpret_cast<char*>(&uuid_size), sizeof(uuid_size));
        if (uuid_size == 0 || uuid_size > 256) {
            throw std::runtime_error("invalid UUID length in gallery: " + gallery_path.string());
        }

        GalleryEntry entry;
        entry.face_template.uuid.resize(uuid_size);
        in.read(entry.face_template.uuid.data(), uuid_size);

        uint32_t template_path_size = 0;
        in.read(reinterpret_cast<char*>(&template_path_size), sizeof(template_path_size));
        if (template_path_size > 4096) {
            throw std::runtime_error("invalid template path length in gallery: " + gallery_path.string());
        }
        std::string template_path(template_path_size, '\0');
        in.read(template_path.data(), template_path_size);
        entry.template_path = template_path;

        in.read(
            reinterpret_cast<char*>(entry.face_template.embedding.data()),
            static_cast<std::streamsize>(entry.face_template.embedding.size() * sizeof(float)));

        if (!in) {
            throw std::runtime_error("truncated gallery: " + gallery_path.string());
        }
        entries.push_back(entry);
    }

    return entries;
}

void write_manifest(
    const std::filesystem::path& manifest_path,
    const std::vector<TemplateRecord>& records) {
    if (!manifest_path.parent_path().empty()) {
        std::filesystem::create_directories(manifest_path.parent_path());
    }

    std::ofstream out(manifest_path);
    if (!out) {
        throw std::runtime_error("unable to write manifest: " + manifest_path.string());
    }

    out << "{\n  \"version\": 1,\n  \"count\": " << records.size() << ",\n  \"entries\": [\n";
    for (size_t i = 0; i < records.size(); ++i) {
        const auto& record = records[i];
        out << "    {\"uuid\": ";
        write_json_string(out, record.face_template.uuid);
        out << ", \"templatePath\": ";
        write_json_string(out, record.template_path.string());
        out << ", \"metadataPath\": ";
        write_json_string(out, record.metadata_path.string());
        out << "}";
        if (i + 1 < records.size()) {
            out << ',';
        }
        out << '\n';
    }
    out << "  ]\n}\n";
}

} // namespace frsl

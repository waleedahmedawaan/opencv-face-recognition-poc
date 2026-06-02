#include "frsl/template_io.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace frsl {
namespace {

#pragma pack(push, 1)
struct TemplateHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t dimensions;
    char uuid[kUuidBytes];
    float left_eye_x;
    float left_eye_y;
    float right_eye_x;
    float right_eye_y;
    float detection_confidence;
    float face_x;
    float face_y;
    float face_width;
    float face_height;
};
#pragma pack(pop)

static_assert(sizeof(TemplateHeader) < 128, "template header should stay compact");

std::string json_escape(const std::string& value) {
    std::ostringstream out;
    for (const char ch : value) {
        switch (ch) {
            case '\\': out << "\\\\"; break;
            case '"': out << "\\\""; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default: out << ch; break;
        }
    }
    return out.str();
}

TemplateHeader make_header(const FaceTemplate& face_template) {
    TemplateHeader header{};
    header.magic = kTemplateMagic;
    header.version = kTemplateVersion;
    header.dimensions = static_cast<uint32_t>(kEmbeddingDimensions);
    std::strncpy(header.uuid, face_template.uuid.c_str(), kUuidBytes - 1);
    header.left_eye_x = face_template.left_eye.x;
    header.left_eye_y = face_template.left_eye.y;
    header.right_eye_x = face_template.right_eye.x;
    header.right_eye_y = face_template.right_eye.y;
    header.detection_confidence = face_template.detection_confidence;
    header.face_x = face_template.face_x;
    header.face_y = face_template.face_y;
    header.face_width = face_template.face_width;
    header.face_height = face_template.face_height;
    return header;
}

void validate_header(const TemplateHeader& header, const std::filesystem::path& path) {
    if (header.magic != kTemplateMagic) {
        throw std::runtime_error("invalid template magic: " + path.string());
    }
    if (header.version != kTemplateVersion) {
        throw std::runtime_error("unsupported template version: " + path.string());
    }
    if (header.dimensions != kEmbeddingDimensions) {
        throw std::runtime_error("unexpected embedding dimensions: " + path.string());
    }
}

} // namespace

void normalize_embedding(std::array<float, kEmbeddingDimensions>& embedding) {
    double sum = 0.0;
    for (const float value : embedding) {
        sum += static_cast<double>(value) * static_cast<double>(value);
    }

    const double norm = std::sqrt(sum);
    if (norm <= 0.0) {
        return;
    }

    for (float& value : embedding) {
        value = static_cast<float>(static_cast<double>(value) / norm);
    }
}

float euclidean_distance_01(
    const std::array<float, kEmbeddingDimensions>& lhs,
    const std::array<float, kEmbeddingDimensions>& rhs) {
    double sum = 0.0;
    for (size_t i = 0; i < kEmbeddingDimensions; ++i) {
        const double delta = static_cast<double>(lhs[i]) - static_cast<double>(rhs[i]);
        sum += delta * delta;
    }

    // Unit-normalized embeddings have Euclidean range [0, 2]. Report [0, 1]
    // for the candidate API, while preserving sort order.
    const double normalized = std::sqrt(sum) / 2.0;
    return static_cast<float>(std::clamp(normalized, 0.0, 1.0));
}

void write_template_file(const std::filesystem::path& path, const FaceTemplate& face_template) {
    if (!path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path());
    }

    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("unable to open template for write: " + path.string());
    }

    const TemplateHeader header = make_header(face_template);
    out.write(reinterpret_cast<const char*>(&header), sizeof(header));
    out.write(
        reinterpret_cast<const char*>(face_template.embedding.data()),
        static_cast<std::streamsize>(face_template.embedding.size() * sizeof(float)));

    if (!out) {
        throw std::runtime_error("failed writing template: " + path.string());
    }
}

FaceTemplate read_template_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("unable to open template for read: " + path.string());
    }

    TemplateHeader header{};
    in.read(reinterpret_cast<char*>(&header), sizeof(header));
    validate_header(header, path);

    FaceTemplate face_template;
    face_template.uuid = std::string(header.uuid);
    face_template.left_eye = {header.left_eye_x, header.left_eye_y};
    face_template.right_eye = {header.right_eye_x, header.right_eye_y};
    face_template.detection_confidence = header.detection_confidence;
    face_template.face_x = header.face_x;
    face_template.face_y = header.face_y;
    face_template.face_width = header.face_width;
    face_template.face_height = header.face_height;

    in.read(
        reinterpret_cast<char*>(face_template.embedding.data()),
        static_cast<std::streamsize>(face_template.embedding.size() * sizeof(float)));

    if (!in) {
        throw std::runtime_error("truncated template: " + path.string());
    }

    return face_template;
}

void write_metadata_file(
    const std::filesystem::path& path,
    const FaceTemplate& face_template,
    const std::filesystem::path& image_path) {
    if (!path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path());
    }

    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("unable to open metadata for write: " + path.string());
    }

    out << std::fixed << std::setprecision(4);
    out << "{\n";
    out << "  \"uuid\": \"" << json_escape(face_template.uuid) << "\",\n";
    out << "  \"sourceImage\": \"" << json_escape(image_path.string()) << "\",\n";
    out << "  \"embeddingDimensions\": " << kEmbeddingDimensions << ",\n";
    out << "  \"detectionConfidence\": " << face_template.detection_confidence << ",\n";
    out << "  \"faceBox\": {"
        << "\"x\": " << face_template.face_x << ", "
        << "\"y\": " << face_template.face_y << ", "
        << "\"width\": " << face_template.face_width << ", "
        << "\"height\": " << face_template.face_height << "},\n";
    out << "  \"eyes\": {"
        << "\"left\": {\"x\": " << face_template.left_eye.x << ", \"y\": " << face_template.left_eye.y << "}, "
        << "\"right\": {\"x\": " << face_template.right_eye.x << ", \"y\": " << face_template.right_eye.y << "}}\n";
    out << "}\n";
}

std::vector<TemplateRecord> load_template_directory(const std::filesystem::path& directory) {
    if (!std::filesystem::is_directory(directory)) {
        throw std::runtime_error("template directory does not exist: " + directory.string());
    }

    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        if (entry.is_regular_file() && entry.path().extension() == ".frt") {
            files.push_back(entry.path());
        }
    }

    std::sort(files.begin(), files.end());

    std::vector<TemplateRecord> records;
    records.reserve(files.size());
    for (const auto& file : files) {
        TemplateRecord record;
        record.face_template = read_template_file(file);
        record.template_path = file;
        record.metadata_path = file;
        record.metadata_path.replace_extension(".json");
        records.push_back(record);
    }

    return records;
}

} // namespace frsl

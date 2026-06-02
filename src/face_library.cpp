#include "frsl/face_library.h"

#include "frsl/gallery.h"
#include "frsl/template_io.h"

#include <opencv2/dnn.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cstring>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct DetectedFace {
    cv::Rect box;
    float confidence = 0.0F;
};

std::string require_string(const char* value, const char* name) {
    if (value == nullptr || std::string(value).empty()) {
        throw std::invalid_argument(std::string("missing required argument: ") + name);
    }
    return value;
}

float confidence_threshold(const FrslModelConfig& config) {
    if (config.detector_confidence_threshold > 0.0F) {
        return config.detector_confidence_threshold;
    }
    return 0.6F;
}

cv::dnn::Net load_detector(const FrslModelConfig& config) {
    const auto detector_config = require_string(config.detector_config_path, "detector_config_path");
    const auto detector_model = require_string(config.detector_model_path, "detector_model_path");
    cv::dnn::Net net = cv::dnn::readNetFromCaffe(detector_config, detector_model);
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    return net;
}

cv::dnn::Net load_embedder(const FrslModelConfig& config) {
    const auto embedder_model = require_string(config.embedder_model_path, "embedder_model_path");
    cv::dnn::Net net = cv::dnn::readNetFromTorch(embedder_model);
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    return net;
}

DetectedFace detect_single_face(
    cv::dnn::Net& detector,
    const cv::Mat& image,
    float threshold) {
    if (image.empty()) {
        throw std::runtime_error("cannot detect face in empty image");
    }

    cv::Mat blob = cv::dnn::blobFromImage(
        image,
        1.0,
        cv::Size(300, 300),
        cv::Scalar(104.0, 177.0, 123.0),
        false,
        false);

    detector.setInput(blob);
    cv::Mat detections = detector.forward();
    const cv::Mat detection_matrix(
        detections.size[2],
        detections.size[3],
        CV_32F,
        detections.ptr<float>());

    std::vector<DetectedFace> faces;
    for (int i = 0; i < detection_matrix.rows; ++i) {
        const float confidence = detection_matrix.at<float>(i, 2);
        if (confidence < threshold) {
            continue;
        }

        const int x1 = static_cast<int>(detection_matrix.at<float>(i, 3) * image.cols);
        const int y1 = static_cast<int>(detection_matrix.at<float>(i, 4) * image.rows);
        const int x2 = static_cast<int>(detection_matrix.at<float>(i, 5) * image.cols);
        const int y2 = static_cast<int>(detection_matrix.at<float>(i, 6) * image.rows);
        cv::Rect box(cv::Point(x1, y1), cv::Point(x2, y2));
        box &= cv::Rect(0, 0, image.cols, image.rows);
        if (box.area() > 0) {
            faces.push_back({box, confidence});
        }
    }

    if (faces.empty()) {
        throw std::runtime_error("no face detected");
    }

    std::sort(faces.begin(), faces.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.confidence > rhs.confidence;
    });

    // Stage 1 is intentionally strict: ambiguous multi-face enrollments should
    // be rejected by the caller instead of silently choosing a random identity.
    if (faces.size() > 1 && faces[1].confidence > threshold) {
        throw std::logic_error("multiple faces detected");
    }

    return faces.front();
}

std::array<float, frsl::kEmbeddingDimensions> extract_embedding(
    cv::dnn::Net& embedder,
    const cv::Mat& image,
    const cv::Rect& face_box) {
    cv::Mat face = image(face_box).clone();
    cv::Mat blob = cv::dnn::blobFromImage(
        face,
        1.0 / 255.0,
        cv::Size(96, 96),
        cv::Scalar(0, 0, 0),
        true,
        false);

    embedder.setInput(blob);
    cv::Mat output = embedder.forward();
    if (output.total() != frsl::kEmbeddingDimensions) {
        throw std::runtime_error("embedder did not produce a 128D vector");
    }

    std::array<float, frsl::kEmbeddingDimensions> embedding{};
    const float* values = output.ptr<float>();
    std::copy(values, values + frsl::kEmbeddingDimensions, embedding.begin());
    frsl::normalize_embedding(embedding);
    return embedding;
}

frsl::FaceTemplate build_template(
    const FrslModelConfig& config,
    const std::filesystem::path& image_path,
    const std::string& uuid) {
    cv::Mat image = cv::imread(image_path.string(), cv::IMREAD_COLOR);
    if (image.empty()) {
        throw std::runtime_error("unable to load image: " + image_path.string());
    }

    cv::dnn::Net detector = load_detector(config);
    cv::dnn::Net embedder = load_embedder(config);
    const DetectedFace face = detect_single_face(detector, image, confidence_threshold(config));

    frsl::FaceTemplate face_template;
    face_template.uuid = uuid;
    face_template.embedding = extract_embedding(embedder, image, face.box);
    face_template.detection_confidence = face.confidence;
    face_template.face_x = static_cast<float>(face.box.x);
    face_template.face_y = static_cast<float>(face.box.y);
    face_template.face_width = static_cast<float>(face.box.width);
    face_template.face_height = static_cast<float>(face.box.height);

    // The SSD detector does not produce landmarks. For Stage 1 metadata we
    // estimate eye anchors from the detected face box so downstream code has a
    // stable manifest schema. A future landmark model can replace this block.
    face_template.left_eye = {
        face_template.face_x + face_template.face_width * 0.35F,
        face_template.face_y + face_template.face_height * 0.38F};
    face_template.right_eye = {
        face_template.face_x + face_template.face_width * 0.65F,
        face_template.face_y + face_template.face_height * 0.38F};

    return face_template;
}

FrslStatus map_exception(const std::exception& error) {
    const std::string message = error.what();
    if (message.find("missing required") != std::string::npos) {
        return FRSL_ERR_INVALID_ARGUMENT;
    }
    if (message.find("readNet") != std::string::npos ||
        message.find("model") != std::string::npos) {
        return FRSL_ERR_MODEL_LOAD;
    }
    if (message.find("load image") != std::string::npos) {
        return FRSL_ERR_IMAGE_LOAD;
    }
    if (message.find("no face") != std::string::npos) {
        return FRSL_ERR_FACE_NOT_FOUND;
    }
    if (message.find("multiple faces") != std::string::npos) {
        return FRSL_ERR_FACE_AMBIGUOUS;
    }
    if (message.find("open") != std::string::npos ||
        message.find("read") != std::string::npos ||
        message.find("write") != std::string::npos) {
        return FRSL_ERR_IO;
    }
    return FRSL_ERR_RUNTIME;
}

void copy_c_string(char* destination, size_t capacity, const std::string& source) {
    if (capacity == 0) {
        return;
    }
    std::strncpy(destination, source.c_str(), capacity - 1);
    destination[capacity - 1] = '\0';
}

} // namespace

extern "C" {

FrslStatus frsl_enroll_image(
    const FrslModelConfig* config,
    const char* image_path,
    const char* uuid,
    const char* template_output_path,
    const char* metadata_output_path) {
    try {
        if (config == nullptr) {
            return FRSL_ERR_INVALID_ARGUMENT;
        }

        const std::filesystem::path image = require_string(image_path, "image_path");
        const std::string uuid_value = require_string(uuid, "uuid");
        const std::filesystem::path template_path = require_string(template_output_path, "template_output_path");
        const std::filesystem::path metadata_path = require_string(metadata_output_path, "metadata_output_path");

        frsl::FaceTemplate face_template = build_template(*config, image, uuid_value);
        frsl::write_template_file(template_path, face_template);
        frsl::write_metadata_file(metadata_path, face_template, image);
        return FRSL_OK;
    } catch (const std::exception& error) {
        return map_exception(error);
    }
}

FrslStatus frsl_finalize_gallery(
    const char* template_directory,
    const char* gallery_output_path,
    const char* manifest_output_path) {
    try {
        const std::filesystem::path directory = require_string(template_directory, "template_directory");
        const std::filesystem::path gallery_path = require_string(gallery_output_path, "gallery_output_path");
        const std::filesystem::path manifest_path = require_string(manifest_output_path, "manifest_output_path");

        const std::vector<frsl::TemplateRecord> records = frsl::load_template_directory(directory);
        frsl::write_gallery(gallery_path, records);
        frsl::write_manifest(manifest_path, records);
        return FRSL_OK;
    } catch (const std::exception& error) {
        return map_exception(error);
    }
}

FrslStatus frsl_search_gallery(
    const FrslModelConfig* config,
    const char* gallery_path,
    const char* manifest_path,
    const char* probe_image_path,
    FrslCandidate* candidates,
    size_t max_candidates,
    size_t* candidate_count) {
    try {
        if (config == nullptr || candidates == nullptr || candidate_count == nullptr) {
            return FRSL_ERR_INVALID_ARGUMENT;
        }

        const std::filesystem::path gallery = require_string(gallery_path, "gallery_path");
        (void)require_string(manifest_path, "manifest_path"); // Manifest is produced for caller metadata joins.
        const std::filesystem::path probe = require_string(probe_image_path, "probe_image_path");

        frsl::FaceTemplate probe_template = build_template(*config, probe, "probe");
        std::vector<frsl::GalleryEntry> entries = frsl::read_gallery(gallery);

        struct ScoredEntry {
            frsl::GalleryEntry entry;
            float distance = 1.0F;
        };

        std::vector<ScoredEntry> scored;
        scored.reserve(entries.size());
        for (const auto& entry : entries) {
            scored.push_back({
                entry,
                frsl::euclidean_distance_01(probe_template.embedding, entry.face_template.embedding)});
        }

        std::sort(scored.begin(), scored.end(), [](const auto& lhs, const auto& rhs) {
            return lhs.distance < rhs.distance;
        });

        const size_t count = std::min(max_candidates, scored.size());
        for (size_t i = 0; i < count; ++i) {
            candidates[i] = {};
            copy_c_string(candidates[i].uuid, sizeof(candidates[i].uuid), scored[i].entry.face_template.uuid);
            copy_c_string(candidates[i].template_path, sizeof(candidates[i].template_path), scored[i].entry.template_path.string());
            candidates[i].distance = scored[i].distance;
            candidates[i].similarity = 1.0F - scored[i].distance;
        }
        *candidate_count = count;
        return FRSL_OK;
    } catch (const std::exception& error) {
        return map_exception(error);
    }
}

const char* frsl_status_message(FrslStatus status) {
    switch (status) {
        case FRSL_OK: return "ok";
        case FRSL_ERR_INVALID_ARGUMENT: return "invalid argument";
        case FRSL_ERR_MODEL_LOAD: return "model load failed";
        case FRSL_ERR_IMAGE_LOAD: return "image load failed";
        case FRSL_ERR_FACE_NOT_FOUND: return "face not found";
        case FRSL_ERR_FACE_AMBIGUOUS: return "multiple faces detected";
        case FRSL_ERR_IO: return "I/O error";
        case FRSL_ERR_RUNTIME: return "runtime error";
        default: return "unknown status";
    }
}

} // extern "C"

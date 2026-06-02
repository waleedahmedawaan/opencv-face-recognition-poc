#pragma once

#include <cstddef>
#include <cstdint>

// C ABI for simple dynamic linking from C, C++, Python ctypes, or other test
// harnesses. The implementation remains C++17 internally.
extern "C" {

enum FrslStatus : int32_t {
    FRSL_OK = 0,
    FRSL_ERR_INVALID_ARGUMENT = 1,
    FRSL_ERR_MODEL_LOAD = 2,
    FRSL_ERR_IMAGE_LOAD = 3,
    FRSL_ERR_FACE_NOT_FOUND = 4,
    FRSL_ERR_FACE_AMBIGUOUS = 5,
    FRSL_ERR_IO = 6,
    FRSL_ERR_RUNTIME = 7
};

struct FrslModelConfig {
    const char* detector_config_path;  // deploy.prototxt for OpenCV SSD face detector
    const char* detector_model_path;   // res10_300x300_ssd_iter_140000.caffemodel
    const char* embedder_model_path;   // nn4.small2.v1.t7 OpenFace 128D embedder
    float detector_confidence_threshold;
};

struct FrslCandidate {
    char uuid[37];
    char template_path[512];
    float distance;    // Euclidean distance, clamped into [0, 1] for ranking output
    float similarity;  // 1 - distance
};

// Enroll one image into a compact binary template and a sidecar manifest row.
FrslStatus frsl_enroll_image(
    const FrslModelConfig* config,
    const char* image_path,
    const char* uuid,
    const char* template_output_path,
    const char* metadata_output_path);

// Merge a directory of *.frt templates plus *.json metadata into one gallery.
FrslStatus frsl_finalize_gallery(
    const char* template_directory,
    const char* gallery_output_path,
    const char* manifest_output_path);

// Search a finalized gallery with one probe image. The caller owns the output
// buffer and chooses max_candidates to keep this ABI allocation-free.
FrslStatus frsl_search_gallery(
    const FrslModelConfig* config,
    const char* gallery_path,
    const char* manifest_path,
    const char* probe_image_path,
    FrslCandidate* candidates,
    size_t max_candidates,
    size_t* candidate_count);

const char* frsl_status_message(FrslStatus status);

} // extern "C"

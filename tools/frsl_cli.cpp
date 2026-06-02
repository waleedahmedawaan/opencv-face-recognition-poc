#include "frsl/face_library.h"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

void usage() {
    std::cerr
        << "frsl_cli - Stage 1 face-recognition shared library harness\n\n"
        << "Commands:\n"
        << "  enroll --detector-config <deploy.prototxt> --detector-model <res10.caffemodel> \\\n"
        << "         --embedder-model <nn4.small2.v1.t7> --image <image> --uuid <uuid> \\\n"
        << "         --template-out <file.frt> --metadata-out <file.json>\n\n"
        << "  finalize --templates <dir> --gallery-out <gallery.frg> --manifest-out <manifest.json>\n\n"
        << "  search --detector-config <deploy.prototxt> --detector-model <res10.caffemodel> \\\n"
        << "         --embedder-model <nn4.small2.v1.t7> --gallery <gallery.frg> \\\n"
        << "         --manifest <manifest.json> --probe <image> [--top-k <n>]\n";
}

std::string get_arg(const std::vector<std::string>& args, const std::string& name) {
    for (size_t i = 0; i + 1 < args.size(); ++i) {
        if (args[i] == name) {
            return args[i + 1];
        }
    }
    return {};
}

FrslModelConfig model_config_from_args(const std::vector<std::string>& args) {
    static std::string detector_config;
    static std::string detector_model;
    static std::string embedder_model;

    detector_config = get_arg(args, "--detector-config");
    detector_model = get_arg(args, "--detector-model");
    embedder_model = get_arg(args, "--embedder-model");

    return {
        detector_config.c_str(),
        detector_model.c_str(),
        embedder_model.c_str(),
        0.6F};
}

int status_to_exit(FrslStatus status) {
    if (status == FRSL_OK) {
        return EXIT_SUCCESS;
    }
    std::cerr << "error: " << frsl_status_message(status) << '\n';
    return EXIT_FAILURE;
}

int enroll(const std::vector<std::string>& args) {
    FrslModelConfig config = model_config_from_args(args);
    const std::string image = get_arg(args, "--image");
    const std::string uuid = get_arg(args, "--uuid");
    const std::string template_out = get_arg(args, "--template-out");
    const std::string metadata_out = get_arg(args, "--metadata-out");

    const FrslStatus status = frsl_enroll_image(
        &config,
        image.c_str(),
        uuid.c_str(),
        template_out.c_str(),
        metadata_out.c_str());

    if (status == FRSL_OK) {
        std::cout << "enrolled uuid=" << uuid << " template=" << template_out << '\n';
    }
    return status_to_exit(status);
}

int finalize(const std::vector<std::string>& args) {
    const std::string templates = get_arg(args, "--templates");
    const std::string gallery_out = get_arg(args, "--gallery-out");
    const std::string manifest_out = get_arg(args, "--manifest-out");

    const FrslStatus status = frsl_finalize_gallery(
        templates.c_str(),
        gallery_out.c_str(),
        manifest_out.c_str());

    if (status == FRSL_OK) {
        std::cout << "gallery=" << gallery_out << " manifest=" << manifest_out << '\n';
    }
    return status_to_exit(status);
}

int search(const std::vector<std::string>& args) {
    FrslModelConfig config = model_config_from_args(args);
    const std::string gallery = get_arg(args, "--gallery");
    const std::string manifest = get_arg(args, "--manifest");
    const std::string probe = get_arg(args, "--probe");
    const std::string top_k_raw = get_arg(args, "--top-k");
    const size_t top_k = top_k_raw.empty() ? 10U : static_cast<size_t>(std::stoul(top_k_raw));

    std::vector<FrslCandidate> candidates(top_k);
    size_t count = 0;
    const FrslStatus status = frsl_search_gallery(
        &config,
        gallery.c_str(),
        manifest.c_str(),
        probe.c_str(),
        candidates.data(),
        candidates.size(),
        &count);

    if (status != FRSL_OK) {
        return status_to_exit(status);
    }

    std::cout << "rank,uuid,distance,similarity,template\n";
    for (size_t i = 0; i < count; ++i) {
        std::cout
            << (i + 1) << ','
            << candidates[i].uuid << ','
            << candidates[i].distance << ','
            << candidates[i].similarity << ','
            << candidates[i].template_path << '\n';
    }
    return EXIT_SUCCESS;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        usage();
        return EXIT_FAILURE;
    }

    const std::string command = argv[1];
    const std::vector<std::string> args(argv + 2, argv + argc);

    try {
        if (command == "enroll") {
            return enroll(args);
        }
        if (command == "finalize") {
            return finalize(args);
        }
        if (command == "search") {
            return search(args);
        }
        usage();
        return EXIT_FAILURE;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}

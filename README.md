# Face Recognition Shared Library

Proof-of-concept C++17 shared library for CPU-only face enrollment, compact
template generation, gallery finalization, and probe search with OpenCV DNN
models.

## Problem Statement

Stage 1 validates a dynamically linkable C++ face-recognition pipeline for
Ubuntu 20.04.3 LTS on x86_64. The library must:

- Load an image from disk.
- Detect exactly one face.
- Extract a 128D face vector using a pretrained OpenCV-compatible DNN model.
- Write a compact binary template to disk.
- Write template metadata such as UUID, face box, and eye coordinates.
- Finalize a gallery by concatenating enrolled templates.
- Search the gallery with a probe image.
- Return candidates sorted by Euclidean distance in the range `[0, 1]`.
- Build as a C++17 dynamically linkable shared library.

## Target Environment

- Ubuntu `20.04.3 LTS` / Linux kernel `5.4.0-91-generic`
- `x86_64`
- `g++ 9.3.0`
- C++17
- CPU processing only
- Single-threaded library behavior
- Process-level parallelism compatible with `fork()`

## Repository Layout

```text
.
├── CMakeLists.txt
├── include/frsl/
│   ├── face_library.h      # C ABI for shared-library callers
│   ├── gallery.h           # Internal gallery helpers
│   └── template_io.h       # Compact binary template format
├── src/
│   ├── face_library.cpp    # OpenCV DNN enrollment/search implementation
│   ├── gallery.cpp         # Gallery and manifest writer/reader
│   └── template_io.cpp     # Template serialization
├── tools/frsl_cli.cpp      # Command-line harness for tests
├── models/README.md        # Runtime model instructions
└── examples/README.md      # Local image fixture notes
```

## Dependencies

Install the build toolchain and OpenCV development package:

```bash
sudo apt update
sudo apt install -y build-essential cmake pkg-config libopencv-dev
```

The proof-of-concept expects these pretrained model files at runtime:

- `deploy.prototxt`
- `res10_300x300_ssd_iter_140000.caffemodel`
- `nn4.small2.v1.t7`

The first two are commonly used with OpenCV's SSD face detector. The Torch
model is the OpenFace 128D embedding network supported by OpenCV DNN.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Build outputs:

- `build/libfrsl.so`
- `build/frsl_cli`

## CLI Workflow

Create a local working area:

```bash
mkdir -p data/templates data/gallery
```

Enroll an image:

```bash
./build/frsl_cli enroll \
  --detector-config models/deploy.prototxt \
  --detector-model models/res10_300x300_ssd_iter_140000.caffemodel \
  --embedder-model models/nn4.small2.v1.t7 \
  --image examples/person-001.jpg \
  --uuid 11111111-1111-1111-1111-111111111111 \
  --template-out data/templates/person-001.frt \
  --metadata-out data/templates/person-001.json
```

Finalize a gallery:

```bash
./build/frsl_cli finalize \
  --templates data/templates \
  --gallery-out data/gallery/gallery.frg \
  --manifest-out data/gallery/manifest.json
```

Search with a probe:

```bash
./build/frsl_cli search \
  --detector-config models/deploy.prototxt \
  --detector-model models/res10_300x300_ssd_iter_140000.caffemodel \
  --embedder-model models/nn4.small2.v1.t7 \
  --gallery data/gallery/gallery.frg \
  --manifest data/gallery/manifest.json \
  --probe examples/probe.jpg \
  --top-k 10
```

Output:

```csv
rank,uuid,distance,similarity,template
1,11111111-1111-1111-1111-111111111111,0.1224,0.8776,
```

## Shared Library API

The public ABI is declared in [`include/frsl/face_library.h`](include/frsl/face_library.h).
It exposes:

- `frsl_enroll_image`
- `frsl_finalize_gallery`
- `frsl_search_gallery`
- `frsl_status_message`

The ABI is C-compatible so another C++ test application can dynamically link
against `libfrsl.so` without depending on C++ name mangling.

## Template Format

Enrollment writes a `.frt` binary template:

- Fixed header with magic/version.
- UUID.
- Face box.
- Estimated eye anchor points.
- Detector confidence.
- 128 `float32` embedding values.

Current template size is roughly `600 bytes`, comfortably below the `32 KB`
maximum.

## Metadata and Manifest

Each enrollment also writes a sidecar `.json` metadata file. Finalizing a
gallery concatenates embeddings into `.frg` and writes a `manifest.json` with
UUID and source template metadata paths. This keeps search fast while preserving
human-readable audit data.

## Notes on Eye Locations

The SSD face detector used for Stage 1 does not return facial landmarks. This
proof of concept estimates left and right eye anchor points from the detected
face box so the metadata schema is stable. A future stage can replace this with
a landmark model without changing the template or manifest concept.

## Performance Considerations

- OpenCV DNN is forced to CPU target.
- The library does not create worker threads.
- Embeddings are L2-normalized once at enrollment/probe time.
- Gallery search is a linear scan over compact vectors.
- For large galleries, future stages can add vector indexing without changing
the CLI contract.

The 1-second enrollment requirement depends on image size, CPU, and model
loading strategy. This proof-of-concept loads models per call to keep the C ABI
stateless and fork-friendly. For production, add a handle-based API that loads
models once per process.

## Stage 1 Limitations

- One face per image; ambiguous multi-face images are rejected.
- No GPU path.
- No anti-spoofing/liveness.
- No model files are vendored.
- Manifest parsing is intentionally not needed for search; the candidate UUID
is returned from the gallery, and callers can join with the manifest.

## Suggested Repository Description

```text
C++17/OpenCV proof-of-concept shared library for CPU-only face enrollment, compact 128D templates, gallery finalization, and Euclidean-distance search.
```

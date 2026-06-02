# Model Files

Stage 1 expects OpenCV-compatible pretrained models to be supplied at runtime.
They are intentionally not committed to this repository because model licenses
and file sizes vary by source.

Recommended proof-of-concept models:

- Face detector config: `deploy.prototxt`
- Face detector weights: `res10_300x300_ssd_iter_140000.caffemodel`
- 128D face embedder: `nn4.small2.v1.t7` OpenFace Torch model

Pass these paths through the CLI:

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

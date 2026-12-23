# pipeline/vendor/ — third-party code copied into this repository

| Folder | Source | Version / commit | Copied | Licence |
|---|---|---|---|---|
| `pyfeat_mt/` | py-feat `feat/multitask/{__init__,model_v2,heads_v3,heads_v26,inference}.py` and constants from `feat/utils/` (`_consts.py`) | PyPI wheel py_feat-2.1.5-py2.py3-none-any.whl (sha256 f05efd61bb5824b6ce16a4dce17d3e6b698901be159310f697d81693b9d1f385) | 2026-10-22 | Code MIT. Weights `py-feat/face_multitask_v2` (`face_multitask_v28.safetensors`): research use only (CC BY-NC 4.0 backbone and dataset terms) |

Only import paths were changed (`feat.multitask` → `pyfeat_mt`). py-feat 2.x itself needs Python ≥ 3.11, so the package is not installed.
The MIT licence of py-feat is in `pyfeat_mt/LICENSE` (copied from the same wheel, `dist-info/licenses/LICENSE`, on 2026-10-30).
The notices that this licence refers to are in `pyfeat_mt/LICENSES/` (copied unchanged from the same wheel, `dist-info/licenses/LICENSES/`, on 2026-12-15: PYFEAT-V1.md, PYFEAT-V2.md, PYFEAT-LIVE.md, DATASETS.md, COMMERCIAL-RETRAINING.md).
Model code that is loaded as a local torch.hub repository (Omnivore for GaT) and the PretrainedSED code are not copied here; they are cloned into `$ADOS_ROOT/models/` (see the top-level README.md, "External models").

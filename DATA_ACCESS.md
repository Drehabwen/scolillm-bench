# Data access and redistribution

ScoliLLM-Bench is built on **Scoliosis1K**. The source dataset and sample-level analysis files are not included in this repository. Do not commit or redistribute raw dataset assets or sample-level analysis files. The public manuscript and figure files omit Figure 1, which uses individual gait data.

## Get the data from the official source

- Project page: https://zhouzi180.github.io/Scoliosis1K/
- Dataset Release Agreement: https://zhouzi180.github.io/Scoliosis1K/static/resources/Scoliosis1k_release_agreement.pdf

Users must obtain the data from the official project and follow its access procedure, including signing the release agreement.

## Why the data are not in this repository

The Scoliosis1K Dataset Release Agreement states, among other restrictions:

- **Redistribution:** the dataset, in whole or in part, shall not be further distributed, published, copied, or disseminated in any manner, whether for commercial gain or non-profit purposes, without prior written approval from the dataset administrator.
- **Modification and commercial use:** the dataset, in whole or in part, shall not be modified or used for commercial purposes.
- **Publication:** including more than 10 still frames or a clip from the dataset in publications requires written approval from the database administrator.

Consult the agreement itself for the full and current terms.

For a conservative public release, this repository excludes:

- pose features and keypoint arrays;
- individual silhouette images, dataset contact sheets, and the original rendered Figure 1;
- sample-level manifests and request JSONL files;
- per-sample predictions, raw model outputs, and token mappings;
- API response caches.

The release contains code, authored prompts, aggregate metrics, manuscript PDFs and source, and rendered figures. Figure 1 is intentionally not distributed in the public repository or the public manuscript PDF. Any use of these materials remains subject to the dataset agreement.

Derived features, predictions, or re-keyed task files may still be treated as part of, or a modification of, the dataset. Before publishing any such material, obtain written permission from the Scoliosis1K dataset administrator.

## Citation of Scoliosis1K

Please cite the dataset papers when using Scoliosis1K:

- Zhou, Z., Liang, J., Peng, Z., Fan, C., An, F., & Yu, S. (2024). *Gait Patterns as Biomarkers: A Video-Based Approach for Classifying Scoliosis.* MICCAI 2024.
- Zhou, Z., Peng, Z., Jin, D., Fan, C., An, F., & Yu, S. (2025). *Pose as Clinical Prior: Learning Dual Representations for Scoliosis Screening.* MICCAI 2025.

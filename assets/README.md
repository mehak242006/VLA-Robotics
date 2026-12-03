# Phase 6C simulation assets

The registry uses 12 additional instances across six categories. Two models are scans. Ten are project-authored procedural approximations described in the manifest. No public training data were ingested.

| Environment | Objects |
| --- | --- |
| Benchmark Lab | Original red, green, blue and yellow cubes, with the original configuration |
| Household Assistant | Two procedural bottles, a procedural red mug and the YCB apple scan |
| Smart Warehouse | Two procedural packages, a procedural cylindrical red container and a procedural green bottle |
| Office Assistant | Two procedural notebooks, the YCB mug scan and a procedural stationery container |

## Sources and attribution

The apple (013) and mug (025) are from the Yale-CMU-Berkeley Object and Model Set, Google scanner 16k distribution, accessed December 3, 2026. The official AWS registry lists **CC BY 4.0**. It permits redistribution and adaptation with attribution, a license link and an indication of changes. The bundled assets retain source UV coordinates and mesh topology. Vertex positions were recentered in metric Z-up coordinates, material definitions were simplified, and textures were resized to 512×512. Raw archives, alternate resolutions and training data are outside the repository. [Maintainers' distribution and attribution](https://registry.opendata.aws/ycb-benchmarks/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

| Scan | Official source archive | Source SHA-256 |
| --- | --- | --- |
| Apple | [013_apple Google 16k](https://ycb-benchmarks.s3.amazonaws.com/data/google/013_apple_google_16k.tgz) | 46249b76379bae26a6f78861b5568ceed25cf1e397530a313430b1d94d57320c |
| Mug | [025_mug Google 16k](https://ycb-benchmarks.s3.amazonaws.com/data/google/025_mug_google_16k.tgz) | 4b640afc1baaa940b66948d1e59426d8da2c5a16558c7c7a118bbe28d0737de5 |

Google Scanned Objects provides downloadable CC BY 4.0 scans through Gazebo Fuel. None were imported because two individual YCB archives covered the first scanned fixtures without a bulk download. The Bullet SDK distributes its source with zlib terms unless otherwise marked. The existing Panda and plane are loaded through the installed PyBullet dependency as before. Asset-specific redistribution terms should be checked before copying additional bundled models. [Google Research announcement](https://research.google/blog/scanned-objects-by-google-research-a-dataset-of-3d-scanned-common-household-items/) · [Bullet SDK](https://github.com/bulletphysics/bullet3)

## Scale, collisions and nominal grasp metadata

The apple and mug use scale (1, 1, 1). Their nominal AABB dimensions are 75.45 × 74.87 × 71.89 mm and 116.98 × 93.13 × 81.30 mm. Dynamic collision uses a convex mesh hull with Bullet-computed inertia. The mug hull fills its handle and cup cavities, and the apple hull omits small concavities. Procedural bottles use compound cylinders. The procedural mug uses a cylindrical body and a box-based handle proxy. Notebooks and packages use box collisions. All masses and friction coefficients are explicit approximations. The [manifest](phase6c_manifest.json) records the sources, geometric scale, collisions, mass, friction, evaluation cohort and limitations.

The aperture screen compares the smaller horizontal bounding extent plus a 6 mm allowance with the configured 80 mm aperture. The scanned mug exceeds this screen. A near-boundary apple may also fail the screen. Bottles, notebooks and boxes still need contact reasoning, appropriate approach direction, gripper/TCP checks and stability validation. Scene initialization checks nominal support footprint and Cartesian XY limits. Physics tests separately check support contact, unintended contacts, velocities and reproducible resets.

## Dataset identity and cohorts

Familiar and held-out tags are fixed per asset identity across every seed and viewpoint. Held-out instances share categories with familiar assets. Irregular tools and deformable accessories are reserved for future category experiments. These tags define prospective task-specific splits. They do not describe foundation-model pretraining. No task-specific training ran. Use source IDs and asset hashes when matching future public datasets to avoid instance crossover.

# Geospatial Headers

Similarity search over observations on and above the WGS-84 ellipsoid: where a device was, how sure it was, which way it looked, how far it saw, and when.
Every residency instantiates the [`basic/`](../basic/README.md) graph over 32-byte observations, ordered by the straight-line chord between their positions.

## Files

The RAM index carries the observation, the relations and the terrain, and each GPU vendor pairs a plain C++ face with its device kit.

- `ram_metric.hpp`: batched squared chords over NumKong's many-to-many kernels, and the terrain kernels lines of sight run on.
- `ram_index.hpp`: the observation, its quantization, the relations, the terrain, the octant selector and the long links.
- `vram_nvidia_index.hpp` and `vram_nvidia_metric.cuh`: the NVIDIA index, its kit, the octant selector and the relation tests on the device.
- `vram_amd_index.hpp` and `vram_amd_metric.hip`: the AMD twin, one kit per wavefront width.

## Observations

One node is one observation, like a photo, a video frame or a sensor fix, and a key may hold several, such as a camera's frames or a vehicle's fixes.
Its position is three Earth-centered, Earth-fixed `i32` coordinates in centimeters, altitude included, 12 of its __32 bytes__.
The rest, the position's deviation, the azimuth and pitch it looked at, its field of view, its range and its time interval, is quantized so that every rounding only widens a test.

Every difference of positions is exact, and the squared chord between two of them is three subtractions and three wide multiply-adds.
The chord orders like the great-circle arc on a sphere and reads 1 mm short of the surface geodesic at 10 km, so the graph never evaluates a transcendental, and callers wanting geodesics compute them for the reported matches.

## Relations

Every question is one walk around the query position, followed by a test of what the walk found:

- `near` keeps entries within the radius, widened by three standard deviations of both positions combined.
- `visible` keeps near entries with a clear line of sight over the index's terrain.
- `sees` keeps near entries whose view cone holds the query, as cameras that see a place.
- `seen` keeps near entries the query's view cone holds, as what a camera sees.

Time narrows every relation alike: when both sides record an interval, the two must overlap within the caller's slack.
A terrain is a north-up geographic grid of heights above the ellipsoid, held by the caller as one buffer or filled on demand by a callback, and lines of sight bend with a seventh of the Earth's curvature for refraction.

## Graph Shape

The surface is a two-dimensional manifold, and the graph is wired for it.
`surface_keep_octants_t` keeps the nearest neighbor in each of eight 45° tangent-plane cones, which contains the minimum spanning tree and routes to any node without scoring candidates against each other.
`draw_long_links` wires four more edges per node, with lengths falling as the inverse square of distance, the exponent that makes greedy descent polylogarithmic on a surface.

## Limits

Geospatial sets keep integer positions and exact tests, and the residencies that cannot match them refuse.

- __No Apple GPUs.__
  No Metal kernel meets the `f64` numerics contract, so Apple GPUs refuse geospatial sets with `unsupported_k`.
- __GPU terrains are buffers.__
  A VRAM index refuses a terrain callback and a `values_per_key` bound, and `visible` without a terrain answers `unsupported_k` everywhere.
- __Terrain paths are planned.__
  A terrain read from a dataset `path` is declared in the C ABI and answers `unsupported_k` in every residency today.
- __NVMe is read-only.__
  A view answers every read verb and refuses every mutation, refinement and reshard included.

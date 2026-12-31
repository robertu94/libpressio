# Procedural dataset approximations

These C++ sources generate deterministic float32 approximations in memory.
They contain coordinate functions and embedded fitted coefficients; tests need
no dataset binaries, fitting tools, model files, or downloads at runtime.

The models come from session `01a29fee-9b06-7dd0-885e-fb47c1965ea9`, originally
in `hoa_review/isabel_approx`. The adaptations remove Isabel's output-writing
`main()`, rename the entry points, and put them in `pressio_test_datasets`.
Adjacent coefficient string literals are joined to keep the original source
size budgets. The coefficients and arithmetic are unchanged. Helpers stay
private to their translation units. Nyx uses the 100 kB model.

| Source | Source bytes | Original artifact | Native dimensions `{x,y,z}` | Representation |
|---|---:|---|---|---|
| `isabel.cc` | 888 | `tiny.cpp` (901 bytes) | `{500,500,100}` | Nine Gaussian cloud lobes |
| `nyx_100kb.cc` | 98,228 | `nyx_100kb.cpp` (99,997 bytes) | `{512,512,512}` | Fourteen Gaussian peaks and 13,706 packed corrections |
| `miranda.cc` | 97,514 | `miranda_100kb.cpp` (99,288 bytes) | `{384,384,256}` | Bilinear height/width maps and a tanh interface |

The original source-size budgets name the model variants; adapted source files
include additional comments and declarations. Nyx's strings encode sparse
correction records; Miranda's string encodes quantized fitted maps. They are
part of the generators, and do not require decoding a full dataset beforehand.

`generators.h` documents each coordinate domain. Callers must supply valid
native coordinates. Fill volumes with x fastest, then y, then z. For example,
the full Nyx volume can be generated with:

```cpp
std::vector<float> values(512 * 512 * 512);
for (int z = 0; z < 512; ++z)
  for (int y = 0; y < 512; ++y)
    for (int x = 0; x < 512; ++x)
      values[(z * 512 + y) * 512 + x] =
          pressio_test_datasets::nyx_density_100kb(x, y, z);
```

## Integration cases

The existing compressor matrix registers lazy factories for the following
native-spacing crops. Origins are `{x,y,z}`; no rescaling is applied.

| Case | Dimensions | Origin | Feature |
|---|---|---|---|
| `3d isabel cloud float` | `{64,64,32}` | `{112,128,0}` | Two cloud lobes |
| `3d nyx 100kb float` | `{32,32,32}` | `{320,176,152}` | Peaks and 367 correction records |
| `3d miranda density float` | `{32,32,64}` | `{176,176,96}` | Density interface |

These three buffers total 896 KiB. The full three native fields would total
about 751 MiB. All integration datasets, including the
original simple cases, are generated only when requested and cached per
dataset for the lifetime of that test process. Discovery, configuration-only
tests, and skipped compressor/data cases generate no buffers. Separate CTest
processes have independent caches and generate only the datasets they use.
Isabel, Nyx, and Miranda use the same `data_test_cases` registry,
`PressioCompressorIntegrationConfigAndData` fixture, and parameterized
`Compress` test as the zero and counting inputs. This retains the matrix's
existing smoke-test behavior for every dataset.

Separate `DatasetGenerators.*` checks cover coordinate references, edge
records, and lazy generation/cache reuse. References come from the original
standalone generator outputs and independently decoded Nyx correction
records, with tolerances for platform math differences.

## Snapshot provenance and limitations

Isabel approximates raw `CLOUDf48.bin.f32`, Nyx approximates raw
`baryon_density.f32`, and Miranda approximates the small early-time
`density.d64` subdomain. Miranda's original snapshot uses float64; the model
returns float32. The models are synthetic test inputs: smooth clouds omit
filaments, Nyx lacks much of the cosmic-web texture, and Miranda's single
interface cannot reproduce every folded column. They do not establish
equivalent compression ratios or errors on the original snapshots.

Original dataset SHA-256 values recorded by the fitting work and local manifests:

| Snapshot | SHA-256 |
|---|---|
| Isabel CLOUDf48 | `c0300b207e87948f183226a0fb93d83924946ae34ae53015d7bfb667724d5000` |
| Nyx baryon density | `352856560d319c207622662484d358bce2198282de4a50c7d5963b97a4f2986d` |
| Miranda early-time density | `efa4b4120f8dd63734b026538e1cc6ea4fadc7fc2d7b8d14ae1ba81629eb6237` |

The pinned source mirrors recorded by the fits are
[Nyx](https://huggingface.co/datasets/sdrbench/nyx/blob/e6ce03914098d6dcdf160cb3fe567e7c784c6edf/512x512x512/baryon_density.f32)
and [Miranda](https://huggingface.co/datasets/sdrbench/miranda/blob/cd543db67fcb47de3c645312f2db9a27198a9af7/256x384x384/density.d64).
Isabel uses CLOUD time 48 from the SDRBench Hurricane ISABEL archive identified
in the original session. These links document provenance; the tests never
fetch them.

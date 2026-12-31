# Procedural datasets for integration tests

We want realistic-looking test inputs without shipping large, opaque dataset binaries. The [XZ Utils compromise](https://www.cisa.gov/news-events/alerts/2024/03/29/reported-supply-chain-compromise-affecting-xz-utils-data-compression-library-cve-2024-3094) showed why test data deserves scrutiny: its build process extracted malicious code from a disguised test file ([NVD description](https://nvd.nist.gov/vuln/detail/CVE-2024-3094)). Small C++ generators make the evaluation code visible and avoid dataset downloads during builds and tests. Embedded constants still need human review; generated source is not a security guarantee.

> **Human reviewers:** This document is largely AI-generated. Verify its claims and inspect the generator code and embedded constants before accepting them.

These are synthetic approximations for software testing. **They are not replacements for the original scientific datasets when comparing compressors, evaluating the state of the art, or reporting compression ratios, speed, or accuracy.** Use the original datasets for those experiments. Clouds, sparse peaks, and density interfaces provide more varied test inputs than zeros and counting sequences, but omit important details of the real fields.

## How the generators work

The [test-only C++ sources](../test/datasets) contain coordinate evaluators and fitted constants. Isabel uses nine Gaussian cloud lobes; Nyx uses fourteen Gaussian peaks plus 13,706 packed voxel corrections; Miranda uses fitted height/width maps and a tanh interface. The evaluators were adapted into `pressio_test_datasets`, with standalone output-writing code removed. Packed strings contain numeric model data, not commands to execute.

To produce a test volume, allocate a float32 buffer and evaluate the selected function at native voxel coordinates, with x varying fastest. [generators.h](../test/datasets/generators.h) declares the functions and valid coordinate ranges. Do not rescale coordinates or label a crop as a full field. Python, NumPy, fitting tools, external model files, and network access are not needed to generate test inputs.

| Generator | Original field and native dimensions `{x,y,z}` | Test crop dimensions | Crop origin `{x,y,z}` |
|---|---|---|---|
| [Isabel](../test/datasets/isabel.cc) | CLOUD, time 48; `{500,500,100}` | `{64,64,32}` | `{112,128,0}` |
| [Nyx](../test/datasets/nyx_100kb.cc) | Raw baryon density; `{512,512,512}` | `{32,32,32}` | `{320,176,152}` |
| [Miranda](../test/datasets/miranda.cc) | Early-time density subdomain; `{384,384,256}` | `{32,32,64}` | `{176,176,96}` |

All generators return float32, including Miranda, whose original snapshot is float64. Casting generated values to double does not restore the original precision.

## Memory and test coverage

The three crops together occupy 896 KiB; full generated volumes would occupy about 751 MiB before compressor workspaces and output buffers. [The integration tests](../test/test_compressor_integration.cc) register lazy factories so test discovery, configuration checks, and skipped cases allocate no dataset buffers. Each requested dataset is generated once and cached within that test process. Separate CTest processes have separate caches, so concurrent tests still multiply memory use.

The crops use the existing compressor smoke-test matrix. [Generator tests](../test/test_dataset_generators.cc) check selected reference values and boundaries; `DatasetGenerators.LazyGenerationIsCachedPerDataset` checks lazy allocation and cache separation. These checks do not prove scientific fidelity or enforce an error bound for every compressor. Build and run tests through `spack install --test=root`, as required by [AGENTS.md](../AGENTS.md).

# CUDA streams

The CUDA memory domains (`cudamalloc` and `cudamallochost`) accept a borrowed
stream through `set_options`:

```cpp
#include <libpressio_ext/cpp/cuda.h>

cudaStream_t stream;
cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
auto domain = libpressio::domain_plugins().build("cudamalloc");
domain->set_options({{"pressio:cuda_stream", std::any(stream)}});
```

The domain option contains the **stream handle by value**, inside `std::any`.
Cloning a domain and creating a non-owning view preserve this setting. The domain
does not destroy the stream. The default is CUDA's default stream.

Device-to-device copies are enqueued on the configured stream without a terminal
wait. Transfers involving host memory complete before returning, since domain
callers may immediately read host results or release temporary host buffers.
Host-to-device transfers use the destination device domain's stream;
device-to-host transfers use the source device domain's stream.
Passing `std::any(cudaStream_t(nullptr))` explicitly selects the default stream.

## Compressors

EIP, cuSZ, cuSZp, and lscomp accept `pressio:cuda_stream`. For compatibility with
cuSZ's existing compressor option, this option is a `void*` pointing to a
`cudaStream_t`, rather than a domain's `std::any` value:

```cpp
compressor->set_options({
    {"pressio:cuda_stream", static_cast<void*>(&stream)}
});
```

The compressor copies the handle and borrows the stream; it does not retain the
pointer to the handle. Without an explicit stream, a private stream is reused.
To select the default stream explicitly, pass a pointer to a `cudaStream_t`
whose value is `nullptr` (not a null option pointer).
EIP is an exception: its C API requires a non-default stream, so selecting the
default stream is rejected by `set_options`.
Copies performed by the wrapper use the same stream as its compression kernels.
EIP initializes scratch on the supplied stream. cuSZ context creation installs
an event dependency on default-stream scratch initialization, so a supplied
nonblocking stream does not race those initial zero-fills. This dependency does
not block the host.
cuSZ also writes archive headers on the default stream. The wrapper installs
the same event dependency after archive creation, before copying the archive
on the configured stream.

Device outputs may still be in flight when a call returns. Chain operations on
the same stream without an intervening synchronization. Before accessing results
on the host or another stream, synchronize or establish an event dependency.
Keep caller-owned inputs, outputs, the compressor, and the stream alive until
their queued uses finish. Synchronize before changing streams, devices, or cached
context configurations. Asynchronous execution failures are reported at the
caller's completion boundary.

Internally staged device archives are retained until completion using CUDA events,
rather than waiting at the end of each decompression call. Output domains carry
the producing stream so a subsequent domain transfer to the host can order its
copy correctly. The stream must remain valid for those domain operations too.

Host archive results and host header inspection still require completion before
the CPU reads them. Underlying compression libraries may also synchronize
internally; configuring a stream does not remove those library-side waits.

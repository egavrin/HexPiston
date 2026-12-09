The decoder uses the GGUF block layouts, fixed codebooks, scalar float conversions, and decode routines from [gguf-org/quantizer at 3d3eed86](https://github.com/gguf-org/quantizer/tree/3d3eed86bf7c2f3f82b0bdf5d87adcdd73b0fb60/src/kernels).
The upstream project documents its independent implementation. The local subset reads each encoded block with `memcpy` for alignment and C++ object lifetime.
The MIT license is in [QUANTIZER-LICENSE](QUANTIZER-LICENSE).

The file `picosha2.h` contains the unmodified SHA-256 implementation and its MIT license from [PicoSHA2 at 161cb3fc](https://github.com/okdshin/PicoSHA2/blob/161cb3fc4170fa7a3eca9e582cebd27cc4d1fe29/picosha2.h).

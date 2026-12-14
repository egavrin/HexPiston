# Compile the production objects, select a core profile with a functioning HMX.
docker run --rm --platform linux/amd64 -v "$QX_TOOLS_ROOT:/job:ro" -v "$PWD:/src:ro" -v "$work:/out" -w /out \
    -e TEST="$test_name" ubuntu:24.04 bash -eu -c '
        ln -s /usr/lib/x86_64-linux-gnu/libncursesw.so.6 /tmp/libncurses.so.5
        export LD_LIBRARY_PATH=/tmp:/job/tool-deps/usr/lib/x86_64-linux-gnu
        sdk=/job/Hexagon_SDK/6.4.0.2
        # Compile the production objects as position-independent code, just
        # like hx/build-dsp.sh. Keep the standalone simulator startup static.
        flags=(-mv81 -mhvx -mhvx-length=128B -mhmx -O2)
        includes=(-I/src/include -I/src/hx -I"$sdk/rtos/qurt/computev81/include/qurt" -I"$sdk/incs" -I"$sdk/incs/stddef")
        /job/Tools/bin/hexagon-clang -std=gnu11 "${flags[@]}" "${includes[@]}" -ffunction-sections -Wno-unused-parameter \
            -c /src/tests/hx/$TEST.c -o check.o
        /job/Tools/bin/hexagon-clang -std=gnu11 "${flags[@]}" "${includes[@]}" -fPIC -c /src/hx/kernel.c -o kernel.o
        /job/Tools/bin/hexagon-clang++ -std=c++14 "${flags[@]}" -ffp-contract=off -fno-exceptions -fno-rtti \
            "${includes[@]}" -ffunction-sections -fPIC -c /src/hx/compact.cpp -o compact.o
        /job/Tools/bin/hexagon-clang++ "${flags[@]}" -Wl,--gc-sections check.o kernel.o compact.o -lhexagon -lm -o check
        /job/Tools/bin/hexagon-sim -mv81qa_1 --simulated_returnval check'

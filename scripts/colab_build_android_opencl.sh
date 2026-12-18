#!/usr/bin/env bash
# Cross-compile Android arm64-v8a llama-server & llama-mtmd-cli with Qualcomm Adreno OpenCL backend.
# Runs on free Colab CPU runtime (no GPU needed, ~3 minutes).
set -euo pipefail

WORKDIR="/content/android_build"
DRIVE_RELEASE="/content/drive/MyDrive/pocketgui_vlm/release"
mkdir -p "$WORKDIR" "$DRIVE_RELEASE"
cd "$WORKDIR"

# 1. Android NDK r27c
if [ ! -d "$WORKDIR/android-ndk-r27c" ]; then
  echo ">>> [1/4] Downloading Android NDK r27c..."
  wget -q https://dl.google.com/android/repository/android-ndk-r27c-linux.zip
  unzip -q android-ndk-r27c-linux.zip
  rm -f android-ndk-r27c-linux.zip
fi
export NDK="$WORKDIR/android-ndk-r27c"

# 2. OpenCL-Headers + OpenCL-ICD-Loader (build arm64 link-time libOpenCL.so)
echo ">>> [2/4] Preparing OpenCL-Headers & arm64 OpenCL-ICD-Loader..."
if [ ! -d "$WORKDIR/OpenCL-Headers" ]; then
  git clone --depth 1 https://github.com/KhronosGroup/OpenCL-Headers "$WORKDIR/OpenCL-Headers"
fi
if [ ! -d "$WORKDIR/OpenCL-ICD-Loader" ]; then
  git clone --depth 1 https://github.com/KhronosGroup/OpenCL-ICD-Loader "$WORKDIR/OpenCL-ICD-Loader"
fi

cmake -S "$WORKDIR/OpenCL-ICD-Loader" -B "$WORKDIR/build-ocl-icd" \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-28 \
  -DOPENCL_ICD_LOADER_HEADERS_DIR="$WORKDIR/OpenCL-Headers" \
  -DBUILD_TESTING=OFF
cmake --build "$WORKDIR/build-ocl-icd" -j"$(nproc)"
OCL_LIB=$(find "$WORKDIR/build-ocl-icd" -name "libOpenCL.so" | head -n 1)
echo "Link-time OpenCL lib: $OCL_LIB"

# 3. Clone llama.cpp
if [ ! -d "$WORKDIR/llama.cpp" ]; then
  echo ">>> [3/4] Cloning llama.cpp..."
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "$WORKDIR/llama.cpp"
fi
COMMIT=$(git -C "$WORKDIR/llama.cpp" rev-parse --short HEAD)
echo "llama.cpp commit: $COMMIT"

# 4. Build Android arm64-v8a OpenCL (Adreno kernels embedded)
echo ">>> [4/4] Building Android arm64-v8a OpenCL (Adreno 740) llama-server + llama-mtmd-cli..."
rm -rf "$WORKDIR/build-android-opencl"
cmake -S "$WORKDIR/llama.cpp" -B "$WORKDIR/build-android-opencl" \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-28 \
  -DGGML_OPENMP=OFF \
  -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_CURL=OFF \
  -DLLAMA_OPENSSL=OFF \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DGGML_OPENCL=ON \
  -DGGML_OPENCL_EMBED_KERNELS=ON \
  -DGGML_OPENCL_USE_ADRENO_KERNELS=ON \
  -DOpenCL_INCLUDE_DIR="$WORKDIR/OpenCL-Headers" \
  -DOpenCL_LIBRARY="$OCL_LIB" \
  -DCMAKE_C_FLAGS="-march=armv8.2-a+dotprod" \
  -DCMAKE_CXX_FLAGS="-march=armv8.2-a+dotprod"

cmake --build "$WORKDIR/build-android-opencl" --target llama-server llama-mtmd-cli -j"$(nproc)"

# Package WITHOUT the stub libOpenCL.so so Xiaomi 13 loads /vendor/lib64/libOpenCL.so directly
rm -rf "$WORKDIR/bin_opencl" && mkdir -p "$WORKDIR/bin_opencl"
cp "$WORKDIR/build-android-opencl/bin/llama-server" "$WORKDIR/build-android-opencl/bin/llama-mtmd-cli" "$WORKDIR/bin_opencl/"
find "$WORKDIR/build-android-opencl" -name "*.so" ! -name "libOpenCL.so" -exec cp {} "$WORKDIR/bin_opencl/" \;
echo "$COMMIT" > "$WORKDIR/bin_opencl/LLAMA_CPP_COMMIT.txt"

tar -czf "$DRIVE_RELEASE/android_arm64_server_opencl.tar.gz" -C "$WORKDIR" bin_opencl
echo "OpenCL build: SUCCESS ($COMMIT)" >> "$DRIVE_RELEASE/android_server_build_info.txt"
ls -lh "$DRIVE_RELEASE/android_arm64_server_opencl.tar.gz"

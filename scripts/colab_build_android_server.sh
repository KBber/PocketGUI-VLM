#!/usr/bin/env bash
# Cross-compile Android arm64-v8a llama-server & llama-mtmd-cli (CPU + Vulkan Adreno GPU)
# and export mmproj-q8_0.gguf. Runs on Colab CPU runtime (no GPU needed).
set -euo pipefail

WORKDIR="/content/android_build"
DRIVE_RELEASE="/content/drive/MyDrive/pocketgui_vlm/release"
mkdir -p "$WORKDIR" "$DRIVE_RELEASE"
cd "$WORKDIR"

# 1. Android NDK r27c (includes Vulkan headers, libvulkan.so, and host glslc)
if [ ! -d "$WORKDIR/android-ndk-r27c" ]; then
  echo ">>> [1/5] Downloading Android NDK r27c..."
  wget -q https://dl.google.com/android/repository/android-ndk-r27c-linux.zip
  unzip -q android-ndk-r27c-linux.zip
  rm -f android-ndk-r27c-linux.zip
fi
export NDK="$WORKDIR/android-ndk-r27c"
GLSLC="$NDK/shader-tools/linux-x86_64/glslc"
echo "NDK: $NDK | glslc: $GLSLC"

# 2. Clone llama.cpp and record exact commit (Rule 5)
if [ ! -d "$WORKDIR/llama.cpp" ]; then
  echo ">>> [2/5] Cloning llama.cpp..."
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "$WORKDIR/llama.cpp"
fi
COMMIT=$(git -C "$WORKDIR/llama.cpp" rev-parse --short HEAD)
echo "llama.cpp commit: $COMMIT" | tee "$DRIVE_RELEASE/android_server_build_info.txt"

COMMON_CMAKE_FLAGS=(
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake"
  -DANDROID_ABI=arm64-v8a
  -DANDROID_PLATFORM=android-28
  -DGGML_OPENMP=OFF
  -DBUILD_SHARED_LIBS=ON
  -DLLAMA_CURL=OFF
  -DLLAMA_OPENSSL=OFF
  -DLLAMA_BUILD_TESTS=OFF
  -DLLAMA_BUILD_EXAMPLES=OFF
  -DCMAKE_C_FLAGS="-march=armv8.2-a+dotprod"
  -DCMAKE_CXX_FLAGS="-march=armv8.2-a+dotprod"
)

# 3. Build CPU arm64-v8a llama-server + llama-mtmd-cli (skip if already in Drive)
if [ -f "$DRIVE_RELEASE/android_arm64_server_cpu.tar.gz" ]; then
  echo ">>> [3/5] CPU package already exists in Drive, skipping."
else
  echo ">>> [3/5] Building Android arm64-v8a CPU llama-server + llama-mtmd-cli..."
  cmake -S llama.cpp -B build-android-cpu "${COMMON_CMAKE_FLAGS[@]}" -DGGML_VULKAN=OFF
  cmake --build build-android-cpu --target llama-server llama-mtmd-cli -j"$(nproc)"

  rm -rf bin_cpu && mkdir -p bin_cpu
  cp build-android-cpu/bin/llama-server build-android-cpu/bin/llama-mtmd-cli bin_cpu/
  find build-android-cpu -name "*.so" -exec cp {} bin_cpu/ \;
  echo "$COMMIT" > bin_cpu/LLAMA_CPP_COMMIT.txt
  tar -czf "$DRIVE_RELEASE/android_arm64_server_cpu.tar.gz" bin_cpu
  ls -lh "$DRIVE_RELEASE/android_arm64_server_cpu.tar.gz"
fi

# 4. Build Vulkan GPU (Adreno 740) arm64-v8a llama-server + llama-mtmd-cli
echo ">>> [4/5] Building Android arm64-v8a Vulkan GPU llama-server + llama-mtmd-cli..."
if [ ! -d "$WORKDIR/Vulkan-Headers" ]; then
  git clone --depth 1 https://github.com/KhronosGroup/Vulkan-Headers "$WORKDIR/Vulkan-Headers"
fi
VK_INC="$WORKDIR/Vulkan-Headers/include"
rm -rf build-android-vulkan
if cmake -S llama.cpp -B build-android-vulkan \
    -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a \
    -DANDROID_PLATFORM=android-28 \
    -DGGML_OPENMP=OFF \
    -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_CURL=OFF \
    -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DCMAKE_C_FLAGS="-march=armv8.2-a+dotprod -I$VK_INC" \
    -DCMAKE_CXX_FLAGS="-march=armv8.2-a+dotprod -I$VK_INC" \
    -DGGML_VULKAN=ON \
    -DVulkan_INCLUDE_DIR="$VK_INC" \
    -DVulkan_GLSLC_EXECUTABLE="$GLSLC" \
  && cmake --build build-android-vulkan --target llama-server llama-mtmd-cli -j"$(nproc)"; then
  rm -rf bin_vulkan && mkdir -p bin_vulkan
  cp build-android-vulkan/bin/llama-server build-android-vulkan/bin/llama-mtmd-cli bin_vulkan/
  find build-android-vulkan -name "*.so" -exec cp {} bin_vulkan/ \;
  echo "$COMMIT" > bin_vulkan/LLAMA_CPP_COMMIT.txt
  tar -czf "$DRIVE_RELEASE/android_arm64_server_vulkan.tar.gz" bin_vulkan
  ls -lh "$DRIVE_RELEASE/android_arm64_server_vulkan.tar.gz"
  echo "Vulkan build: SUCCESS ($COMMIT)" >> "$DRIVE_RELEASE/android_server_build_info.txt"
else
  echo "⚠️ Vulkan build failed; CPU package is still ready." | tee -a "$DRIVE_RELEASE/android_server_build_info.txt"
fi

# 5. Export mmproj-q8_0.gguf from mmproj-f16.gguf using host llama-quantize
echo ">>> [5/5] Quantizing mmproj-f16.gguf -> mmproj-q8_0.gguf..."
if [ -f "$DRIVE_RELEASE/mmproj-f16.gguf" ] && [ ! -f "$DRIVE_RELEASE/mmproj-q8_0.gguf" ]; then
  cmake -S llama.cpp -B build-host -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
  cmake --build build-host --target llama-quantize -j"$(nproc)"
  if ./build-host/bin/llama-quantize "$DRIVE_RELEASE/mmproj-f16.gguf" /content/mmproj-q8_0.gguf Q8_0; then
    cp /content/mmproj-q8_0.gguf "$DRIVE_RELEASE/mmproj-q8_0.gguf"
    ls -lh "$DRIVE_RELEASE/mmproj-q8_0.gguf"
    echo "mmproj-q8_0: SUCCESS" >> "$DRIVE_RELEASE/android_server_build_info.txt"
  else
    echo "⚠️ llama-quantize declined mmproj-f16.gguf; use convert_hf_to_gguf.py --mmproj --outtype q8_0 instead." | tee -a "$DRIVE_RELEASE/android_server_build_info.txt"
  fi
fi

echo "=== All done! Artifacts in $DRIVE_RELEASE ==="
ls -lh "$DRIVE_RELEASE"

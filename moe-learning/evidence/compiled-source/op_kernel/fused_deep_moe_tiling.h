/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 * Description: FusedDeepMoe tilingData definition file
 * Create: 2025-07-19
 * Note:
 * History: 2025-07-19 create FusedDeepMoe tilingData definition file
 */

#ifndef FUSED_DEEP_MOE_TILING_H
#define FUSED_DEEP_MOE_TILING_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

// #define DEBUG_SPACE
#ifdef DEBUG_SPACE
;
#else
    #define ENABLE_REUSE_MEMORY
#endif
namespace Cam {

struct IPCDataOffset
{
    int64_t x1TokenOffset;
    int64_t x1ScaleOffset;
    int64_t x1FlagOffset;
    int64_t y2TokenOffset;
};

struct WorkSpaceOffset
{
    // MM1/GMM1-Swiglu input
    int64_t shareX1TokenOffset;
    int64_t shareX1ScaleOffset;
    // MM1/GMM1-Swiglu output
    int64_t shareSwigluOffset;
    int64_t swigluOffset;
    // MM2/GMM2 input
    int64_t shareX2TokenOffset;
    int64_t x2TokenOffset;
    int64_t shareX2ScaleOffset;
    int64_t x2ScaleOffset;

    int64_t shareMm1SwapSpaceOffset; // 交换空间，用于C->V数据交换
    int64_t shareMm2SwapSpaceOffset; // 交换空间，用于C->V数据交换
    int64_t gmm1SwapSpaceOffset; // 交换空间，用于C->V数据交换
    int64_t gmm2SwapSpaceOffset; // 交换空间，用于C->V数据交换
    int64_t shallowY2TokenOffset; // 浅融合使用，已反量化无scale
    int64_t expandIdxOffset; // dispatch时token在远端索引
    int64_t epSendCountOffset; // 纵向的前缀和，在dispatch阶段用于计算token在每个rank内的偏移
    int64_t allRankSendCountOffset; // 所有rank给所有专家发送的token数
    int64_t epTokenCountOffset; // 横向的前缀和，在combine阶段用于反推token来自哪个rank
};

struct FusedDeepMoeInfo {
    uint32_t epRankSize;           // epRankSize
    uint32_t epRankId;             // epRankId
    uint32_t moeExpertNum;         // moe expert number
    uint32_t moeExpertNumPerRank;  // moe expert number per rank
    uint32_t quantMode;            // reserved, from quant_mode attr
    uint32_t mxActStorageFp4;      // non-zero when gmm weight dtype is FP4; workspace sizing only
    uint32_t globalBs;             // globalBs = BS * worldSize
    uint32_t bs;                   // bs
    uint32_t k;                    // k
    uint32_t h;                    // h
    uint32_t aicNum;               // aicNum
    uint32_t aivNum;               // aivNum
    uint32_t roundRecvTokenNum;     // maximum routed tokens received in one round
    uint64_t totalUbSize;
    uint64_t totalWinSize;
    uint64_t gmm1HLen;
    uint64_t shareGmm1HLen;  // shared expert gmm1 hidden length
    bool isTensorList;
};

struct FusedDeepMoeTilingData {
    Mc2InitTiling mc2InitTiling;
    Mc2CcTiling mc2CcTiling;
    FusedDeepMoeInfo fusedDeepMoeInfo;
    IPCDataOffset ipcDataOffset;
    WorkSpaceOffset workSpaceOffset;
};

// constexpr uint32_t GM_ALIGN_BYTE = 512;
// constexpr uint32_t CUSTOM_PRELOAD_STAGES = 1;
// constexpr uint32_t CUSTOM_L1_STAGES = 2;
// constexpr uint32_t CUSTOM_L0A_STAGES = 2;
// constexpr uint32_t CUSTOM_L0B_STAGES = 2;
// constexpr uint32_t CUSTOM_L0C_STAGES = 1;
// constexpr bool CUSTOM_ENABLE_UNIT_FLAG = true;
// constexpr bool CUSTOM_ENABLE_SHUFFLE_K = true;

constexpr uint32_t GMM1_L1M = 256;
constexpr uint32_t GMM1_L1N = 256;
constexpr uint32_t GMM1_L1K = 256;
constexpr uint32_t GMM1_L0K = 128;
constexpr uint32_t GMM1_EPIM = 64;
constexpr uint32_t GMM1_SWIZZLE_OFFSET = 3;
constexpr uint32_t GMM1_SWIZZLE_DIRECTION = 0;

// constexpr uint32_t GMM2_L1A_STAGES = 4;
// constexpr uint32_t GMM2_L1B_STAGES = 2;
// constexpr uint32_t GMM2_L0A_STAGES = 4;
// constexpr uint32_t GMM2_L0B_STAGES = 2;
constexpr uint32_t GMM2_L1M = 256;
constexpr uint32_t GMM2_L1N = 256;
constexpr uint32_t GMM2_L1K = 256;
constexpr uint32_t GMM2_L0K = 128;
constexpr uint32_t GMM2_EPIM = 64;
constexpr uint32_t GMM2_SWIZZLE_OFFSET = 3;
constexpr uint32_t GMM2_SWIZZLE_DIRECTION = 0;

// constexpr uint32_t WORKSPACE_STAGES = 4;
constexpr uint32_t MX_FP4_QUANT_MODE = 4U;

constexpr uint32_t EXEC_FLAG_W4A8 = (1U << 0);
constexpr uint32_t EXEC_FLAG_TENSOR_LIST = (1U << 1);
constexpr uint32_t EXEC_FLAG_X_ACTIVE_MASK = (1U << 2);
constexpr uint32_t EXEC_FLAG_SHARED_EXPERT = (1U << 3);
constexpr uint32_t EXEC_FLAG_SMOOTH_QUANT = (1U << 4);

// quant_mode attr value for W4A8 (weight fp4, activation quantized to fp8).
constexpr uint32_t W4A8_QUANT_MODE = 1U;

} // namespace Cam
#endif  // FUSED_DEEP_MOE_TILING_H

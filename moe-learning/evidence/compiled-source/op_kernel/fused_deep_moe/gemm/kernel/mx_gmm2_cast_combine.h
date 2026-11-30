/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMM_KERNEL_MX_GMM2_CAST_COMBINE_H
#define CATLASS_GEMM_KERNEL_MX_GMM2_CAST_COMBINE_H

#include "ascendc/basic_api/interface/kernel_operator_list_tensor_intf.h"
#include "../../raw_distributed/cam_moe_distribute_combine.h"
#include "../../fused_deep_moe_utils.h"
#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/detail/callback.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

using namespace Cam;

namespace Catlass::Gemm::Kernel {
namespace GMM2 {
    // Lazy B-prologue layout selection: only resolves BlockMmad::TileCopy::LayoutPrologueB
    // when W4A8 (the plain MX tile copy has no such alias).
    template <bool W4A8, class BlockMmad>
    struct W4A8PrologueLayout {
        using type = EmptyClass;
    };
    template <class BlockMmad>
    struct W4A8PrologueLayout<true, BlockMmad> {
        using type = typename BlockMmad::TileCopy::LayoutPrologueB;
    };
    // constexpr uint64_t SOFT_SYNC_OFFSET = 982 * 1024;
    constexpr int64_t AIV_NUM_PER_GROUP = 2;
    constexpr int64_t CORE_NUM_PER_GROUP = 3;
    constexpr int64_t INT32_COUNT_PER_BLOCK = 32 / sizeof(int32_t);
}

#if (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)

// Template for GroupedMxMatmulSliceM kernel
template <
    TemplateMC2TypeClass,
    class BlockMmad_,
    class BlockEpilogue_,
    class BlockScheduler_,
    class ElementGroupList_,
    class BlockPrologue_ = void
>
class MxGmm2CastCombine {
public:
    using BlockMmad = BlockMmad_;
    using BlockPrologue = BlockPrologue_;
    using ArchTag = typename BlockMmad::ArchTag;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementMxScaleA = typename BlockMmad::TileCopy::ElementMxScaleA;
    using LayoutMxScaleA = typename BlockMmad::TileCopy::LayoutMxScaleA;
    using ElementMxScaleB = typename BlockMmad::TileCopy::ElementMxScaleB;
    using LayoutMxScaleB = typename BlockMmad::TileCopy::LayoutMxScaleB;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;
    ///////////////////////////////////////////
    using ElementD = ExpandXType;
    //////////////////////////////////////////

    using ElementAccumulator = typename BlockMmad::ElementAccumulator;

    using BlockEpilogue = BlockEpilogue_;
    using EpilogueParams = typename BlockEpilogue::Params;

    using ElementGroupList = ElementGroupList_;
    using BlockScheduler = BlockScheduler_;
    static constexpr uint32_t L1_TILE_M = tla::get<0>(L1TileShape{});
    static constexpr uint32_t L1_TILE_N = tla::get<1>(L1TileShape{});
    static constexpr uint32_t L1_TILE_K = tla::get<2>(L1TileShape{});

    static constexpr bool IS_W4A8 = ((EXEC_FLAG & EXEC_FLAG_W4A8) != 0) &&
        AscendC::Std::is_one_of_v<WeightType, float4_e2m1x2_t, float4_e1m2x2_t>;

    // Check given epilogue should be void
    // static_assert(std::is_void_v<BlockEpilogue_>, "Current kernel: MxGmm2CastCombine does not support epilogue.");


    /// Parameters structure
    struct Params {
        // Data members
        GemmCoord problemShape;
        uint32_t problemCount;
        __gm__ ElementGroupList *ptrGroupList;
        __gm__ ElementA *ptrA, *ptrSharedA;
        LayoutA layoutA, layoutSharedA;
        __gm__ ElementB *ptrB, *ptrSharedB;
        LayoutB layoutB, layoutSharedB;
        // W4A8 only: runtime fp4 (Weight4BitnZ) layout for V0's cast prologue
        // (kSize/nSize come from its originShape); EmptyClass otherwise.
        typename GMM2::W4A8PrologueLayout<IS_W4A8, BlockMmad>::type
            layoutPrologueB, layoutSharedPrologueB;
        __gm__ ElementMxScaleA *ptrMxScaleA, *ptrSharedMxScaleA;
        LayoutMxScaleA layoutMxScaleA, layoutSharedMxScaleA;
        __gm__ ElementMxScaleB *ptrMxScaleB, *ptrSharedMxScaleB;
        LayoutMxScaleB layoutMxScaleB, layoutSharedMxScaleB;
        __gm__ ElementC *ptrC, *ptrSharedC;
        LayoutC layoutC;
        __gm__ ElementD *ptrD, *ptrSharedD;

        __gm__ Mc2MoeContext *mc2Context_;

        GemmCoord sharedProblemShape;
        uint32_t roundRecvNum;
        uint32_t roundIdx;
        uint32_t *roundNum;
        void *combiner;

        // Methods
        CATLASS_HOST_DEVICE
        Params() {}

        CATLASS_HOST_DEVICE
        Params(
            GemmCoord const &problemShape_, uint32_t problemCount_, GM_ADDR ptrGroupList_,
            GM_ADDR ptrA_, LayoutA const &layoutA_,
            GM_ADDR ptrB_, LayoutB const &layoutB_,
            GM_ADDR ptrMxScaleA_, LayoutMxScaleA layoutMxScaleA_,
            GM_ADDR ptrMxScaleB_, LayoutMxScaleB layoutMxScaleB_,
            GM_ADDR ptrC_, LayoutC const &layoutC_,
            GM_ADDR ptrD_,
            GemmCoord const &sharedProblemShape_, 
            GM_ADDR ptrSharedA_, LayoutA const &layoutSharedA_,
            GM_ADDR ptrSharedB_, LayoutB const &layoutSharedB_,
            GM_ADDR ptrSharedMxScaleA_, LayoutMxScaleA layoutSharedMxScaleA_,
            GM_ADDR ptrSharedMxScaleB_, LayoutMxScaleB layoutSharedMxScaleB_,
            GM_ADDR ptrSharedC_,
            GM_ADDR ptrSharedD_,
            GM_ADDR hcclContext_,
            uint32_t roundRecvNum_, uint32_t roundIdx_, uint32_t *roundNum_,
            void *combiner_,
            typename GMM2::W4A8PrologueLayout<IS_W4A8, BlockMmad>::type layoutPrologueB_ = {},
            typename GMM2::W4A8PrologueLayout<IS_W4A8, BlockMmad>::type layoutSharedPrologueB_ = {}
        ) : problemShape(problemShape_),
            problemCount(problemCount_), ptrGroupList(reinterpret_cast<__gm__ ElementGroupList *>(ptrGroupList_)),
            ptrA(reinterpret_cast<__gm__ ElementA *>(ptrA_)), layoutA(layoutA_),
            ptrB(reinterpret_cast<__gm__ ElementB *>(ptrB_)), layoutB(layoutB_),
            ptrMxScaleA(reinterpret_cast<__gm__ ElementMxScaleA *>(ptrMxScaleA_)), layoutMxScaleA(layoutMxScaleA_),
            ptrMxScaleB(reinterpret_cast<__gm__ ElementMxScaleB *>(ptrMxScaleB_)), layoutMxScaleB(layoutMxScaleB_),
            ptrC(reinterpret_cast<__gm__ ElementC *>(ptrC_)), layoutC(layoutC_),
            ptrD(reinterpret_cast<__gm__ ElementD *>(ptrD_)),
            sharedProblemShape(sharedProblemShape_),
            ptrSharedA(reinterpret_cast<__gm__ ElementA *>(ptrSharedA_)), layoutSharedA(layoutSharedA_),
            ptrSharedB(reinterpret_cast<__gm__ ElementB *>(ptrSharedB_)), layoutSharedB(layoutSharedB_),
            ptrSharedMxScaleA(reinterpret_cast<__gm__ ElementMxScaleA *>(ptrSharedMxScaleA_)), layoutSharedMxScaleA(layoutSharedMxScaleA_),
            ptrSharedMxScaleB(reinterpret_cast<__gm__ ElementMxScaleB *>(ptrSharedMxScaleB_)), layoutSharedMxScaleB(layoutSharedMxScaleB_),
            ptrSharedC(reinterpret_cast<__gm__ ElementC *>(ptrSharedC_)),
            ptrSharedD(reinterpret_cast<__gm__ ElementD *>(ptrSharedD_)),
            mc2Context_(reinterpret_cast<__gm__ Mc2MoeContext *>(hcclContext_)),
            roundRecvNum(roundRecvNum_), roundIdx(roundIdx_), roundNum(roundNum_),
            combiner(combiner_), layoutPrologueB(layoutPrologueB_), layoutSharedPrologueB(layoutSharedPrologueB_)
        {}
    };

    // Methods
    CATLASS_DEVICE
    MxGmm2CastCombine(Params const &params) {
        // winContext_ = (__gm__ Mc2Kernel::HcclOpParam *)AscendC::GetHcclContext<AscendC::HCCL_GROUP_ID_0>();
        mc2Context_ = params.mc2Context_;
        syncGmAddr = (GM_ADDR)(params.mc2Context_->ipcBuffer_[params.mc2Context_->rankId] + params.mc2Context_->rankId * CAM_EP_RANK_OFFSET_STEP);
    }

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE
    void operator()(Params const &params);

    CATLASS_DEVICE
    void RunRoutedExpertAic(Params const &params, uint32_t &startCoreIdx, BlockMmad &blockMmad,
        Callback &callbackAfterFixpipe) {
        uint32_t coreIdx = AscendC::GetBlockIdx();
        uint32_t coreNum = AscendC::GetBlockNum();

        AscendC::GlobalTensor<ElementA> gmA;
        AscendC::GlobalTensor<ElementMxScaleA> gmMxScaleA;
        AscendC::GlobalTensor<ElementB> gmB;
        AscendC::GlobalTensor<ElementMxScaleB> gmMxScaleB;
        AscendC::GlobalTensor<ElementC> gmC;
        uint32_t currentM = 0;

        AscendC::GlobalTensor<ElementGroupList> groupList;
        groupList.SetGlobalBuffer(params.ptrGroupList);
        gmA.SetGlobalBuffer(params.ptrA);
        gmC.SetGlobalBuffer(params.ptrC);
        AscendC::ListTensorDesc gmBlistTensorDesc(reinterpret_cast<__gm__ void *>(params.ptrB));
        AscendC::ListTensorDesc gmBScalelistTensorDesc(reinterpret_cast<__gm__ void *>(params.ptrMxScaleB));

        int64_t gmGroupOffsetB = 0;
        int64_t gmGroupOffsetMxScaleA = 0;
        int64_t gmGroupOffsetMxScaleB = 0;
        int64_t mxScaleAlignedK = static_cast<int64_t>(CeilDiv<MX_BASEK_FACTOR>(params.problemShape.k()) * MX_SCALE_COPY_GROUP_NUM);

        int64_t totalM = 0;
        auto tensorA = tla::MakeTensor(gmA, params.layoutA, Arch::PositionGM{});
        auto tensorC = tla::MakeTensor(gmC, params.layoutC, Arch::PositionGM{});

        for (uint32_t groupIdx = 0; groupIdx < params.problemCount; ++groupIdx) {
            gmMxScaleA.SetGlobalBuffer(params.ptrMxScaleA + gmGroupOffsetMxScaleA);
            if constexpr (EXEC_FLAG & EXEC_FLAG_TENSOR_LIST) {
                gmB.SetGlobalBuffer(gmBlistTensorDesc.GetDataPtr<ElementB>(groupIdx));
                gmMxScaleB.SetGlobalBuffer(gmBScalelistTensorDesc.GetDataPtr<ElementMxScaleB>(groupIdx));
            } else {
                gmB.SetGlobalBuffer(gmBlistTensorDesc.GetDataPtr<ElementB>(0) + gmGroupOffsetB);
                gmMxScaleB.SetGlobalBuffer(gmBScalelistTensorDesc.GetDataPtr<ElementMxScaleB>(0) + gmGroupOffsetMxScaleB);
            }
            currentM = FlushAndGetValue<ElementGroupList>(groupList, groupIdx);
            GemmCoord inGroupProblemShape{currentM, params.problemShape.n(), params.problemShape.k()};

            BlockScheduler matmulBlockScheduler(inGroupProblemShape, MakeCoord(L1_TILE_M, L1_TILE_N));
            uint32_t coreLoops = matmulBlockScheduler.GetCoreLoops();

            if (CeilDiv(currentM, L1_TILE_M) == 1) {
                gmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            } else {
                gmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
            }

            uint32_t startLoopIdx;
            if (coreIdx < startCoreIdx) {
                startLoopIdx = coreIdx + coreNum - startCoreIdx;
            } else {
                startLoopIdx = coreIdx - startCoreIdx;
            }

            auto tensorB = tla::MakeTensor(gmB, params.layoutB, Arch::PositionGM{});
            auto tensorMxScaleA = tla::MakeTensor(gmMxScaleA, params.layoutMxScaleA, Arch::PositionGM{});
            auto tensorMxScaleB = tla::MakeTensor(gmMxScaleB, params.layoutMxScaleB, Arch::PositionGM{});

            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
                GemmCoord blockCoord = matmulBlockScheduler.GetBlockCoord(loopIdx);
                GemmCoord actualBlockShape = matmulBlockScheduler.GetActualBlockShape(blockCoord);

                auto tensorBlockA = GetTile(tensorA,
                    tla::MakeCoord(totalM + blockCoord.m() * L1_TILE_M, blockCoord.k() * L1_TILE_K),
                    tla::MakeShape(actualBlockShape.m(), actualBlockShape.k()));

                auto tensorBlockB = GetTile(tensorB,
                    tla::MakeCoord(blockCoord.k() * L1_TILE_K, blockCoord.n() * L1_TILE_N),
                    tla::MakeShape(actualBlockShape.k(), actualBlockShape.n()));

                auto tensorBlockC = GetTile(tensorC,
                    tla::MakeCoord(totalM + blockCoord.m() * L1_TILE_M, blockCoord.n() * L1_TILE_N),
                    tla::MakeShape(actualBlockShape.m(), actualBlockShape.n()));

                auto tensorBlockMxScaleA = GetTile(
                    tensorMxScaleA,
                    tla::MakeCoord(blockCoord.m() * L1_TILE_M, blockCoord.k() * L1_TILE_K / MX_SCALE_GROUP_NUM),
                    tla::MakeShape(actualBlockShape.m(), CeilDiv<MX_SCALE_GROUP_NUM>(actualBlockShape.k())));

                auto tensorBlockMxScaleB = GetTile(
                    tensorMxScaleB,
                    tla::MakeCoord(blockCoord.k() * L1_TILE_K / MX_SCALE_GROUP_NUM, blockCoord.n() * L1_TILE_N),
                    tla::MakeShape(CeilDiv<MX_SCALE_GROUP_NUM>(actualBlockShape.k()), actualBlockShape.n()));

                if constexpr (IS_W4A8) {
                    // W4A8 B tile is cast into L1B by V0's prologue; the blockMmad
                    // waits on the per-stage flags and consumes it directly.
                    blockMmad(tensorBlockA, tensorBlockC, actualBlockShape,
                        tensorBlockMxScaleA, tensorBlockMxScaleB);
                } else {
                    blockMmad(tensorBlockA, tensorBlockB, tensorBlockC, actualBlockShape,
                        tensorBlockMxScaleA, tensorBlockMxScaleB);
                }
                callbackAfterFixpipe();
            }
            totalM += inGroupProblemShape.m();
            if constexpr (!(EXEC_FLAG & EXEC_FLAG_TENSOR_LIST)) {
                if constexpr (AscendC::Std::is_one_of_v<ElementB, float4_e2m1x2_t, float4_e1m2x2_t>) {
                    gmGroupOffsetB += std::is_same_v<LayoutB, layout::ColumnMajor> ?
                        CeilDiv<2>(inGroupProblemShape.k()) * inGroupProblemShape.n() :
                        CeilDiv<2>(inGroupProblemShape.n()) * inGroupProblemShape.k();
                } else {
                    gmGroupOffsetB += inGroupProblemShape.k() * inGroupProblemShape.n();
                }
                gmGroupOffsetMxScaleB += mxScaleAlignedK * inGroupProblemShape.n();
            }
            gmGroupOffsetMxScaleA += inGroupProblemShape.m() * mxScaleAlignedK;

            startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
        }

        if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
            blockMmad.template SynchronizeBlock<decltype(tensorC)>();
        }
    }

    CATLASS_DEVICE
    void RunSharedExpertAic(Params const &params, uint32_t &startCoreIdx, BlockMmad &blockMmad,
        Callback &callbackAfterFixpipe) {
        // W4A8: the a8w4 mmad has no B GM->L1 path; the shared-expert fp4 W2 is
        // cast into L1B by the paired V0 (RunSharedExpertCastAiv) and the mmad
        // consumes it directly, exactly like the routed experts.
        uint32_t coreIdx = AscendC::GetBlockIdx();
        uint32_t coreNum = AscendC::GetBlockNum();

        AscendC::GlobalTensor<ElementA> gmA;
        AscendC::GlobalTensor<ElementMxScaleA> gmMxScaleA;
        AscendC::GlobalTensor<ElementB> gmB;
        AscendC::GlobalTensor<ElementMxScaleB> gmMxScaleB;
        AscendC::GlobalTensor<ElementC> gmC;
        uint32_t currentM = params.sharedProblemShape.m();
        gmA.SetGlobalBuffer(params.ptrSharedA);
        gmMxScaleA.SetGlobalBuffer(params.ptrSharedMxScaleA);
        gmB.SetGlobalBuffer(params.ptrSharedB);
        gmMxScaleB.SetGlobalBuffer(params.ptrSharedMxScaleB);
        gmC.SetGlobalBuffer(params.ptrSharedC);
        GemmCoord inGroupProblemShape{currentM, params.sharedProblemShape.n(), params.sharedProblemShape.k()};

        BlockScheduler matmulBlockScheduler(inGroupProblemShape, MakeCoord(L1_TILE_M, L1_TILE_N));
        uint32_t coreLoops = matmulBlockScheduler.GetCoreLoops();

        if (CeilDiv(currentM, L1_TILE_M) == 1) {
            gmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        } else {
            gmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
        }

        uint32_t startLoopIdx;
        if (coreIdx < startCoreIdx) {
            startLoopIdx = coreIdx + coreNum - startCoreIdx;
        } else {
            startLoopIdx = coreIdx - startCoreIdx;
        }

        auto tensorA = tla::MakeTensor(gmA, params.layoutSharedA, Arch::PositionGM{});
        auto tensorMxScaleA = tla::MakeTensor(gmMxScaleA, params.layoutSharedMxScaleA, Arch::PositionGM{});
        auto tensorB = tla::MakeTensor(gmB, params.layoutSharedB, Arch::PositionGM{});
        auto tensorMxScaleB = tla::MakeTensor(gmMxScaleB, params.layoutSharedMxScaleB, Arch::PositionGM{});
        auto tensorC = tla::MakeTensor(gmC, params.layoutC, Arch::PositionGM{});
        for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
            GemmCoord blockCoord = matmulBlockScheduler.GetBlockCoord(loopIdx);
            GemmCoord actualBlockShape = matmulBlockScheduler.GetActualBlockShape(blockCoord);

            auto tensorBlockA = GetTile(tensorA,
                tla::MakeCoord(blockCoord.m() * L1_TILE_M, blockCoord.k() * L1_TILE_K),
                tla::MakeShape(actualBlockShape.m(), actualBlockShape.k()));

            auto tensorBlockB = GetTile(tensorB,
                tla::MakeCoord(blockCoord.k() * L1_TILE_K, blockCoord.n() * L1_TILE_N),
                tla::MakeShape(actualBlockShape.k(), actualBlockShape.n()));

            auto tensorBlockC = GetTile(tensorC,
                tla::MakeCoord(blockCoord.m() * L1_TILE_M, blockCoord.n() * L1_TILE_N),
                tla::MakeShape(actualBlockShape.m(), actualBlockShape.n()));

            auto tensorBlockMxScaleA = GetTile(
                tensorMxScaleA,
                tla::MakeCoord(blockCoord.m() * L1_TILE_M, blockCoord.k() * L1_TILE_K / MX_SCALE_GROUP_NUM),
                tla::MakeShape(actualBlockShape.m(), CeilDiv<MX_SCALE_GROUP_NUM>(actualBlockShape.k())));

            auto tensorBlockMxScaleB = GetTile(
                tensorMxScaleB,
                tla::MakeCoord(blockCoord.k() * L1_TILE_K / MX_SCALE_GROUP_NUM, blockCoord.n() * L1_TILE_N),
                tla::MakeShape(CeilDiv<MX_SCALE_GROUP_NUM>(actualBlockShape.k()), actualBlockShape.n()));

            if constexpr (IS_W4A8) {
                // W4A8 B tile is cast into L1B by V0's prologue; the blockMmad
                // waits on the per-stage flags and consumes it directly.
                blockMmad(tensorBlockA, tensorBlockC, actualBlockShape,
                    tensorBlockMxScaleA, tensorBlockMxScaleB);
            } else {
                blockMmad(tensorBlockA, tensorBlockB, tensorBlockC, actualBlockShape,
                    tensorBlockMxScaleA, tensorBlockMxScaleB);
            }
            callbackAfterFixpipe();
        }

        startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
        if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
            blockMmad.template SynchronizeBlock<decltype(tensorC)>();
        }
    }

    // W4A8: AIC pre-sets one "L1B buffer free" flag per B stage so V0's cast
    // prologue can start writing before the first mmad call consumes a stage.
    CATLASS_DEVICE
    void PresetL1BFreeFlags()
    {
        if constexpr (IS_W4A8) {
            using MMAD = BlockMmad;
            for (uint32_t i = 0; i < MMAD::L1B_STAGES; i++) {
                AscendC::CrossCoreSetFlag<MMAD::AIC_SYNC_AIV_MODE, PIPE_MTE1>(
                    MMAD::AIC_SYNC_AIV_FLAG + i);
            }
        }
    }

    // W4A8: V0 drains the pre-set "buffer free" flags (one per B stage) after its
    // last cast, keeping the set/wait counts balanced per kernel invocation.
    CATLASS_DEVICE
    void DrainL1BFreeFlags()
    {
        if constexpr (IS_W4A8) {
            using MMAD = BlockMmad;
            for (uint32_t i = 0; i < MMAD::L1B_STAGES; i++) {
                AscendC::CrossCoreWaitFlag<MMAD::AIC_SYNC_AIV_MODE, PIPE_MTE3>(
                    MMAD::AIC_SYNC_AIV_FLAG + i);
            }
        }
    }

    template <>
    CATLASS_DEVICE
    void operator()<AscendC::AIC>(Params const &params)
    {
        AscendC::ICachePreLoad(1);

        BlockScheduler blockScheduler;
        BlockMmad blockMmad(resource);
        uint32_t currentRoundNum = params.roundNum == nullptr ? 1 : *(params.roundNum);
        bool isRoundMode = params.roundIdx != UINT32_MAX;
        bool isFinal = isRoundMode && params.roundIdx >= currentRoundNum;
        // W4A8: release the B-stage free flags so V0's cast can start. Preset
        // whenever the mmad will consume L1B: the routed matmul on the !isFinal
        // calls, and the shared-expert matmul on the finalize call (where V0
        // casts the shared fp4 W2 into L1B). An unconditional preset would leak
        // 2 set flags (mode 0x4, same ids) when no mmad consumes L1B.
        if (!isFinal || (EXEC_FLAG & EXEC_FLAG_SHARED_EXPERT)) {
            PresetL1BFreeFlags();
        }

        uint32_t startCoreIdx = 0;
        aicSetFunc = {reinterpret_cast<__gm__ int32_t *>(syncGmAddr + IPCStateOffset::Gmm2Combine::SYNC_FLAG_OFFSET), static_cast<int32_t>(AscendC::GetBlockIdx())};
        Callback callbackAfterFixpipe = MakeCallback(&aicSetFunc);
        if (!isFinal) {
            RunRoutedExpertAic(params, startCoreIdx, blockMmad, callbackAfterFixpipe);
        }
        if (!isRoundMode || isFinal) {
            if constexpr (EXEC_FLAG & EXEC_FLAG_SHARED_EXPERT) {
                RunSharedExpertAic(params, startCoreIdx, blockMmad, callbackAfterFixpipe);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    CATLASS_DEVICE
    void RunRoutedExpertAiv(Params const &params, BlockEpilogue &blockEpilogue,
        uint32_t &startCoreIdx, uint32_t &target) {
        uint32_t coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        uint32_t coreNum = AscendC::GetBlockNum();

        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer(params.ptrC);
        AscendC::GlobalTensor<ElementGroupList> groupList;
        groupList.SetGlobalBuffer(params.ptrGroupList);

        AscendC::GlobalTensor<ElementD> gmD;
        gmD.SetGlobalBuffer(params.ptrD);

        uint32_t currentM = 0;
        int64_t totalM = 0;

        auto tensorC = tla::MakeTensor(gmC, params.layoutC, Arch::PositionGM{});
        auto tensorD = tla::MakeTensor(gmD, params.layoutC, Arch::PositionGM{});

        for (uint32_t groupIdx = 0; groupIdx < params.problemCount; ++groupIdx) {
            currentM = FlushAndGetValue<ElementGroupList>(groupList, groupIdx);
            uint32_t groupRoundStart = params.roundIdx == UINT32_MAX ?
                static_cast<uint32_t>(totalM) :
                params.roundIdx * params.roundRecvNum + static_cast<uint32_t>(totalM);
            GemmCoord inGroupProblemShape{currentM, params.problemShape.n(), params.problemShape.k()};
            BlockScheduler matmulBlockScheduler(inGroupProblemShape, MakeCoord(L1_TILE_M, L1_TILE_N));
            uint32_t coreLoops = matmulBlockScheduler.GetCoreLoops();

            uint32_t startLoopIdx;
            if (coreIdx < startCoreIdx) {
                startLoopIdx = coreIdx + coreNum - startCoreIdx;
            } else {
                startLoopIdx = coreIdx - startCoreIdx;
            }

            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
                GemmCoord blockCoord = matmulBlockScheduler.GetBlockCoord(loopIdx);
                GemmCoord actualBlockShape = matmulBlockScheduler.GetActualBlockShape(blockCoord);

                auto tensorBlockC = GetTile(tensorC,
                    tla::MakeCoord(totalM + blockCoord.m() * L1_TILE_M, blockCoord.n() * L1_TILE_N),
                    tla::MakeShape(actualBlockShape.m(), actualBlockShape.n()));

                auto tensorBlockD = GetTile(tensorD,
                    tla::MakeCoord(totalM + blockCoord.m() * L1_TILE_M, blockCoord.n() * L1_TILE_N),
                    tla::MakeShape(actualBlockShape.m(), actualBlockShape.n()));

                CheckSyncFlag(
                    reinterpret_cast<__gm__ int32_t*>(
                        syncGmAddr + IPCStateOffset::Gmm2Combine::SYNC_FLAG_OFFSET),
                    static_cast<int32_t>(coreIdx), target);
                target += 1;
                blockEpilogue(tensorBlockC, tensorBlockD, actualBlockShape, groupIdx,
                              groupRoundStart + blockCoord.m() * L1_TILE_M,
                              blockCoord.n() * L1_TILE_N);
            }

            totalM += inGroupProblemShape.m();

            startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    CATLASS_DEVICE
    void RunSharedExpertAiv(Params const &params, BlockEpilogue &blockEpilogue,
        uint32_t startCoreIdx, uint32_t &target) {
        uint32_t coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        uint32_t coreNum = AscendC::GetBlockNum();

        if (AscendC::GetSubBlockIdx() == 0) {
            // In W4A8, subblock0 already posts SEND at the operator start
            // (the W4A8-combine handshake), so the paired subblock's ProcessCombine
            // SEND wait (:825) is already served. Posting SEND again here would
            // leak an extra SEND flag onto subblock1 and hang task completion.
            // Non-W4A8 posts its only SEND here, so keep it in that build.
            if constexpr (!IS_W4A8) {
                AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(MoeDistributeCombineImpl::SEND_SYNC_EVENT_ID);
            }
            AscendC::GlobalTensor<ElementC> gmC;
            gmC.SetGlobalBuffer(params.ptrSharedC);
            AscendC::GlobalTensor<ElementD> gmD;
            gmD.SetGlobalBuffer(params.ptrSharedD);
            auto tensorC = tla::MakeTensor(gmC, params.layoutC, Arch::PositionGM{});
            auto tensorD = tla::MakeTensor(gmD, params.layoutC, Arch::PositionGM{});
            uint32_t currentM = params.sharedProblemShape.m();
            GemmCoord inGroupProblemShape{currentM, params.sharedProblemShape.n(), params.sharedProblemShape.k()};
            BlockScheduler matmulBlockScheduler(inGroupProblemShape, MakeCoord(L1_TILE_M, L1_TILE_N));
            uint32_t coreLoops = matmulBlockScheduler.GetCoreLoops();

            uint32_t startLoopIdx;
            if (coreIdx < startCoreIdx) {
                startLoopIdx = coreIdx + coreNum - startCoreIdx;
            } else {
                startLoopIdx = coreIdx - startCoreIdx;
            }

            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
                GemmCoord blockCoord = matmulBlockScheduler.GetBlockCoord(loopIdx);
                GemmCoord actualBlockShape = matmulBlockScheduler.GetActualBlockShape(blockCoord);

                auto tensorBlockC = GetTile(tensorC,
                    tla::MakeCoord(blockCoord.m() * L1_TILE_M, blockCoord.n() * L1_TILE_N),
                    tla::MakeShape(actualBlockShape.m(), actualBlockShape.n()));

                auto tensorBlockD = GetTile(tensorD,
                    tla::MakeCoord(blockCoord.m() * L1_TILE_M, blockCoord.n() * L1_TILE_N),
                    tla::MakeShape(actualBlockShape.m(), actualBlockShape.n()));

                CheckSyncFlag(reinterpret_cast<__gm__ int32_t*>(syncGmAddr + IPCStateOffset::Gmm2Combine::SYNC_FLAG_OFFSET), static_cast<int32_t>(coreIdx), target);
                target += 1;
                blockEpilogue(tensorBlockC, tensorBlockD, actualBlockShape, UINT32_MAX, 0, 0);
            }
            AscendC::CrossCoreWaitFlag(MoeDistributeCombineImpl::SEND_SYNC_EVENT_ID);
            AscendC::CrossCoreWaitFlag(MoeDistributeCombineImpl::RECV_SYNC_EVENT_ID);
        }
    }

    CATLASS_DEVICE
    void CleanSoftSync()
    {
        uint32_t coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        Arch::CrossCoreBarrier<0x1, PIPE_MTE3>();
        if (AscendC::GetSubBlockIdx() == 0) {
            AscendC::GlobalTensor<int32_t> softSyncTensor;
            softSyncTensor.SetGlobalBuffer(
                (__gm__ int32_t*)(syncGmAddr + IPCStateOffset::Gmm2Combine::SYNC_FLAG_OFFSET));
            AscendC::LocalTensor<int32_t> tmpZeroLocalTensor =
                resource.ubBuf.template GetBufferByByte<int32_t>(0);
            AscendC::Duplicate(tmpZeroLocalTensor, (int32_t)0, GMM2::INT32_COUNT_PER_BLOCK);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(
                softSyncTensor[coreIdx * CVSoftSync::SOFT_SYNC_SPACE_SIZE / sizeof(int32_t)],
                tmpZeroLocalTensor, GMM2::INT32_COUNT_PER_BLOCK);
        }
    }

    // W4A8: V0 casts all routed experts' fp4 W2 into the paired AIC's L1B from
    // the start of GMM2 (V0 has no other work here). Mirrors the AIC routed
    // loop: same group list, same scheduler, same startCoreIdx rotation, one
    // full-width B tile per mmad call (GMM2's N is not split in two).
    CATLASS_DEVICE
    void RunRoutedExpertCastAiv(Params const &params, void *prologueParams, void *blockPrologue,
        uint32_t &startCoreIdx)
    {
        using ElementPrologueB = typename BlockMmad::TileCopy::ElementPrologueB;
        using LayoutPrologueB = typename BlockMmad::TileCopy::LayoutPrologueB;
        using PrologueParams = typename BlockPrologue::Params;
        PrologueParams &prologueParamsRef = *reinterpret_cast<PrologueParams *>(prologueParams);
        BlockPrologue &blockPrologueRef = *reinterpret_cast<BlockPrologue *>(blockPrologue);

        uint32_t coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        uint32_t coreNum = AscendC::GetBlockNum();

        AscendC::GlobalTensor<ElementPrologueB> gmB;
        AscendC::ListTensorDesc gmBlistTensorDesc(reinterpret_cast<__gm__ void *>(params.ptrB));
        int64_t gmGroupOffsetB = 0;
        if constexpr (!(EXEC_FLAG & EXEC_FLAG_TENSOR_LIST)) {
            // fp4 (Weight4BitnZ, k x n) per-group bytes: n rows * k/2 bytes per row
            gmGroupOffsetB += CeilDiv<2>(params.problemShape.k()) * params.problemShape.n();
        }

        AscendC::GlobalTensor<ElementGroupList> groupList;
        groupList.SetGlobalBuffer(params.ptrGroupList);

        int64_t totalM = 0;
        for (uint32_t groupIdx = 0; groupIdx < params.problemCount; ++groupIdx) {
            uint32_t currentM = FlushAndGetValue<ElementGroupList>(groupList, groupIdx);
            GemmCoord inGroupProblemShape{currentM, params.problemShape.n(), params.problemShape.k()};

            if constexpr (EXEC_FLAG & EXEC_FLAG_TENSOR_LIST) {
                gmB.SetGlobalBuffer(gmBlistTensorDesc.GetDataPtr<ElementPrologueB>(groupIdx));
            } else {
                gmB.SetGlobalBuffer(gmBlistTensorDesc.GetDataPtr<ElementPrologueB>(0) + gmGroupOffsetB * groupIdx);
            }

            BlockScheduler matmulBlockScheduler(inGroupProblemShape, MakeCoord(L1_TILE_M, L1_TILE_N));
            uint32_t coreLoops = matmulBlockScheduler.GetCoreLoops();

            if (CeilDiv(currentM, L1_TILE_M) == 1) {
                gmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            } else {
                gmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
            }

            uint32_t startLoopIdx;
            if (coreIdx < startCoreIdx) {
                startLoopIdx = coreIdx + coreNum - startCoreIdx;
            } else {
                startLoopIdx = coreIdx - startCoreIdx;
            }

            auto tensorGmB = tla::MakeTensor(gmB, prologueParamsRef.layoutPrologueB, Arch::PositionGM{});
            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
                GemmCoord blockCoord = matmulBlockScheduler.GetBlockCoord(loopIdx);
                GemmCoord actualBlockShape = matmulBlockScheduler.GetActualBlockShape(blockCoord);
                auto tensorBlockB = GetTile(tensorGmB,
                    tla::MakeCoord(blockCoord.k() * L1_TILE_K, blockCoord.n() * L1_TILE_N),
                    tla::MakeShape(actualBlockShape.k(), actualBlockShape.n()));
                blockPrologueRef(tensorBlockB, actualBlockShape, prologueParamsRef);
            }

            startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
            totalM += inGroupProblemShape.m();
        }
    }

    // W4A8: V0 casts the shared expert's fp4 W2 into the paired AIC's L1B.
    // Mirrors the AIC shared loop: same scheduler (M=bs, N=shareN, K=shareK),
    // same startCoreIdx rotation, one full-width B tile per mmad call. The
    // shared weight is a single GM B (no group list), so there is no group loop.
    // Uses the caller-supplied prologueParams whose layoutPrologueB is set to
    // the shared fp4 layout by the caller before this call.
    CATLASS_DEVICE
    void RunSharedExpertCastAiv(Params const &params, void *prologueParams, void *blockPrologue,
        uint32_t &startCoreIdx)
    {
        using ElementPrologueB = typename BlockMmad::TileCopy::ElementPrologueB;
        using LayoutPrologueB = typename BlockMmad::TileCopy::LayoutPrologueB;
        using PrologueParams = typename BlockPrologue::Params;
        PrologueParams &prologueParamsRef = *reinterpret_cast<PrologueParams *>(prologueParams);
        BlockPrologue &blockPrologueRef = *reinterpret_cast<BlockPrologue *>(blockPrologue);

        uint32_t coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        uint32_t coreNum = AscendC::GetBlockNum();

        AscendC::GlobalTensor<ElementPrologueB> gmB;
        gmB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementPrologueB *>(params.ptrSharedB));

        uint32_t currentM = params.sharedProblemShape.m();
        GemmCoord inGroupProblemShape{currentM, params.sharedProblemShape.n(), params.sharedProblemShape.k()};
        BlockScheduler matmulBlockScheduler(inGroupProblemShape, MakeCoord(L1_TILE_M, L1_TILE_N));
        uint32_t coreLoops = matmulBlockScheduler.GetCoreLoops();

        if (CeilDiv(currentM, L1_TILE_M) == 1) {
            gmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        } else {
            gmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
        }

        uint32_t startLoopIdx;
        if (coreIdx < startCoreIdx) {
            startLoopIdx = coreIdx + coreNum - startCoreIdx;
        } else {
            startLoopIdx = coreIdx - startCoreIdx;
        }

        auto tensorGmB = tla::MakeTensor(gmB, prologueParamsRef.layoutPrologueB, Arch::PositionGM{});
        for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += coreNum) {
            GemmCoord blockCoord = matmulBlockScheduler.GetBlockCoord(loopIdx);
            GemmCoord actualBlockShape = matmulBlockScheduler.GetActualBlockShape(blockCoord);
            auto tensorBlockB = GetTile(tensorGmB,
                tla::MakeCoord(blockCoord.k() * L1_TILE_K, blockCoord.n() * L1_TILE_N),
                tla::MakeShape(actualBlockShape.k(), actualBlockShape.n()));
            blockPrologueRef(tensorBlockB, actualBlockShape, prologueParamsRef);
        }

        startCoreIdx = (startCoreIdx + coreLoops) % coreNum;
    }

    template <>
    CATLASS_DEVICE
    void operator()<AscendC::AIV>(Params const &params) {
        auto *combiner = (MoeDistributeCombineImpl::CamMoeDistributeCombine<TemplateMC2TypeFunc> *)params.combiner;

        uint32_t currentRoundNum = params.roundNum == nullptr ? 1 : *(params.roundNum);
        bool isRoundMode = params.roundIdx != UINT32_MAX;
        bool isFinal = isRoundMode && params.roundIdx >= currentRoundNum;
        bool runCombine = !isRoundMode || isFinal;
        {
            if (runCombine && AscendC::GetSubBlockIdx() == 0) {
                AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(
                    MoeDistributeCombineImpl::RECV_SYNC_EVENT_ID);
                if constexpr (IS_W4A8) {
                    AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(
                        MoeDistributeCombineImpl::SEND_SYNC_EVENT_ID);
                }
            }
            if constexpr (IS_W4A8) {
                // V0 casts W2 for the paired AIC; the blockMmad waits on the
                // per-stage flags and consumes directly. The routed W2 cast runs
                // when the AIC runs its routed loop (!isFinal); the shared W2
                // cast runs when the AIC runs its shared matmul (runCombine).
                // Both share one prologue whose l1BListId/flag state rotates
                // continuously (routed then shared), matching the AIC's
                // startCoreIdx rotation.
                if (AscendC::GetSubBlockIdx() == 0 &&
                    (!isFinal || (runCombine && (EXEC_FLAG & EXEC_FLAG_SHARED_EXPERT)))) {
                    // runtime fp4 layout (k/n in originShape) comes from the Func.
                    typename BlockPrologue::Params prologueParams{
                        L1TileShape{}, params.layoutPrologueB, false, resource};
                    uint32_t castStartCoreIdx = 0;
                    {
                        BlockPrologue blockPrologue(prologueParams);
                        if (!isFinal) {
                            RunRoutedExpertCastAiv(params, &prologueParams, &blockPrologue, castStartCoreIdx);
                        }
                        if constexpr (EXEC_FLAG & EXEC_FLAG_SHARED_EXPERT) {
                            if (runCombine) {
                                prologueParams.layoutPrologueB = params.layoutSharedPrologueB;
                                RunSharedExpertCastAiv(params, &prologueParams, &blockPrologue, castStartCoreIdx);
                                prologueParams.layoutPrologueB = params.layoutPrologueB;
                            }
                        }
                        DrainL1BFreeFlags();
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
                }
            }
            BlockEpilogue blockEpilogue(resource, combiner->GetCalcInfo());
            uint32_t target = 1;
            uint32_t startCoreIdx = 0;
            if constexpr (IS_W4A8) {
                if (!isFinal && AscendC::GetSubBlockIdx() == 1) {
                    RunRoutedExpertAiv(params, blockEpilogue, startCoreIdx, target);
                }
            } else {
                if (!isFinal) {
                    RunRoutedExpertAiv(params, blockEpilogue, startCoreIdx, target);
                }
            }
            if (runCombine) {
                if constexpr (EXEC_FLAG & EXEC_FLAG_SHARED_EXPERT) {
                    RunSharedExpertAiv(params, blockEpilogue, startCoreIdx, target);
                }
            }
        }
        if (!runCombine) {
            CleanSoftSync();
            return;
        }

        icache_preload(4);
        if constexpr (EXEC_FLAG & EXEC_FLAG_SHARED_EXPERT) {
            if (AscendC::GetSubBlockIdx() == 1) {
                resource.pipe.Init();
                combiner->TPipeSet(&resource.pipe);
                combiner->ProcessCombine();
                combiner->TPipeSet(nullptr);
                resource.pipe.Destroy();
            }
        } else {
            if (AscendC::GetSubBlockIdx() == 0) {
                if constexpr (IS_W4A8) {
                    AscendC::CrossCoreWaitFlag<0x0, PIPE_MTE3>(
                        MoeDistributeCombineImpl::RECV_SYNC_EVENT_ID);
                    AscendC::CrossCoreWaitFlag<0x0, PIPE_MTE3>(
                        MoeDistributeCombineImpl::SEND_SYNC_EVENT_ID);
                } else {
                    resource.pipe.Init();
                    combiner->TPipeSet(&resource.pipe);
                    combiner->AllToAllSend();
                    combiner->TPipeSet(nullptr);
                    resource.pipe.Destroy();
                }
            } else {
                resource.pipe.Init();
                combiner->TPipeSet(&resource.pipe);
                combiner->ReducePermute();
                combiner->TPipeSet(nullptr);
                resource.pipe.Destroy();
            }
        }

        CleanSoftSync();
    }

private:
    friend struct AicSetFunc;
    struct AicSetFunc {
        CATLASS_DEVICE
        AicSetFunc() = default;

        CATLASS_DEVICE
        void operator()() const
        {
            EncreaseSyncFlag(flagAddr, idx);
        }

        __gm__ int32_t *flagAddr;
        int32_t idx;
    };

    AicSetFunc aicSetFunc;

    AscendC::GlobalTensor<GM_ADDR> epWinContext_;
    __gm__ Mc2Kernel::HcclOpParam *winContext_;
    __gm__ Mc2MoeContext *mc2Context_;
    GM_ADDR syncGmAddr;
    Arch::Resource<ArchTag> resource;
};

#endif // (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)

} // namespace Catlass::Gemm::Kernel

#endif // CATLASS_GEMM_KERNEL_MX_GMM2_CAST_COMBINE_H

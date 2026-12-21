#ifndef ADD_RMS_NORM_MOE_TILING_DATA_H
#define ADD_RMS_NORM_MOE_TILING_DATA_H

#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(AddRmsNormMoeTilingData)
TILING_DATA_FIELD_DEF(uint64_t, normOrShared);
TILING_DATA_FIELD_DEF(uint64_t, qTokens);
TILING_DATA_FIELD_DEF(uint64_t, qTokenScale);
TILING_DATA_FIELD_DEF(uint64_t, routerLogits);
TILING_DATA_FIELD_DEF(uint64_t, sharedGateUp);
TILING_DATA_FIELD_DEF(uint64_t, sharedActivated);
TILING_DATA_FIELD_DEF(uint64_t, sharedGate);
TILING_DATA_FIELD_DEF(uint64_t, probabilities);
TILING_DATA_FIELD_DEF(uint64_t, pOfSlot);
TILING_DATA_FIELD_DEF(uint64_t, slotOfP);
TILING_DATA_FIELD_DEF(uint64_t, shardCounts);
TILING_DATA_FIELD_DEF(uint64_t, expertOffsets);
TILING_DATA_FIELD_DEF(uint64_t, expertTileOffsets);
TILING_DATA_FIELD_DEF(uint64_t, expertSlots);
TILING_DATA_FIELD_DEF(uint64_t, hidden);
TILING_DATA_FIELD_DEF(uint64_t, hiddenScale);
TILING_DATA_FIELD_DEF(uint64_t, expertStripe);
TILING_DATA_FIELD_DEF(uint64_t, expertSlotBytes);
TILING_DATA_FIELD_DEF(uint64_t, expertAccumulatorOffset);
TILING_DATA_FIELD_DEF(uint64_t, expertRawOffset);
TILING_DATA_FIELD_DEF(uint64_t, scaleCache);
TILING_DATA_FIELD_DEF(uint64_t, routedTokenScale);
TILING_DATA_FIELD_DEF(uint64_t, control);
TILING_DATA_FIELD_DEF(uint32_t, rows);
TILING_DATA_FIELD_DEF(uint32_t, hiddenSize);
TILING_DATA_FIELD_DEF(uint32_t, intermediate);
TILING_DATA_FIELD_DEF(uint32_t, experts);
TILING_DATA_FIELD_DEF(uint32_t, topK);
TILING_DATA_FIELD_DEF(uint32_t, roundBeforeRms);
TILING_DATA_FIELD_DEF(float, epsilon);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(AddRmsNormMoe, AddRmsNormMoeTilingData)
}  // namespace optiling
#endif

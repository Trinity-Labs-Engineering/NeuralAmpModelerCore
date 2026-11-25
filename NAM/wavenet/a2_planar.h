#pragma once

#if defined(NAM_ENABLE_A2_FAST) && defined(__aarch64__) && !defined(NAM_DISABLE_A2_PLANAR)
  #define NAM_A2_PLANAR 1

  #include "../dsp.h"

namespace nam::wavenet::a2_fast
{
std::unique_ptr<DSP> create_a2_planar_nano(const std::vector<float>& weights, double expected_sample_rate);
}
#endif

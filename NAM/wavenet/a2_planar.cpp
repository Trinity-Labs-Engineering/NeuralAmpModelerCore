// AArch64 Lite kernel from NeuralAmpModelerCore PR #313, d01960c04708.
#if defined(NAM_ENABLE_A2_FAST)

  #include "a2_planar.h"

  #if defined(NAM_A2_PLANAR)

    #include <algorithm>
    #include <array>
    #include <cstddef>
    #include <cstring>
    #include <iterator>
    #include <memory>
    #include <sstream>
    #include <stdexcept>
    #include <string>
    #include <utility>
    #include <vector>

    #include <arm_neon.h>

    #include "a2_fast.h"

namespace nam
{
namespace wavenet
{
namespace a2_fast
{

namespace
{

/// Packed weights indexed by a compile-time lane for AArch64 by-element FMA.
template <int NV>
struct LaneWeights
{
  static constexpr int kFloats = 4 * NV;

  float32x4_t v[NV];

  inline explicit LaneWeights(const float* q)
  {
    for (int u = 0; u < NV; u++)
      v[u] = vld1q_f32(q + 4 * u);
  }

  /// Weight I broadcast to every lane.
  template <int I>
  inline float32x4_t dup() const
  {
    static_assert(I >= 0 && I < kFloats, "weight index out of range");
    return vdupq_laneq_f32(v[I / 4], I % 4);
  }

  /// acc + s * w[I], one rounding.
  template <int I>
  inline float32x4_t fma(float32x4_t acc, float32x4_t s) const
  {
    static_assert(I >= 0 && I < kFloats, "weight index out of range");
    return vfmaq_laneq_f32(acc, s, v[I / 4], I % 4);
  }

  /// s * w[I], one rounding. Seeds a chain where an FMA against zero would
  /// otherwise be needed; both are one rounding of w*x, so this is exact either
  /// way and just saves the init.
  template <int I>
  inline float32x4_t mul(float32x4_t s) const
  {
    static_assert(I >= 0 && I < kFloats, "weight index out of range");
    return vmulq_laneq_f32(s, v[I / 4], I % 4);
  }
};

// -----------------------------------------------------------------------------
// Weights
//
// Parsed in exactly A2FastModel::_load_weights' order -- which is the generic
// WaveNet's order -- into exactly its layout, so the two engines are fed
// identical numbers and only the kernel differs.
// -----------------------------------------------------------------------------
template <int C>
struct PlanarLayerWeights
{
  int kernel_size = 0;
  int dilation = 0;
  int max_lookback = 0; // (kernel_size - 1) * dilation

  /// kernel_size * C * C floats. Tap k, output i, input j lives at [k*C*C + j*C + i].
  std::vector<float> conv_w;
  std::array<float, C> conv_b{};
  /// Input mixin (condition size 1 -> C), no bias.
  std::array<float, C> mixin_w{};
  /// layer1x1 (C -> C), column-major: [j*C + i] is bottleneck j to output i.
  std::array<float, C * C> l1x1_w{};
  std::array<float, C> l1x1_b{};
};

template <int C>
struct PlanarWeights
{
  /// Rechannel (input size 1 -> C), no bias.
  std::array<float, C> rechannel_w{};
  std::array<PlanarLayerWeights<C>, kNumLayers> layers;
  /// Head rechannel (C -> 1), kernel 16. At tap k the matrix is 1 x C.
  std::array<std::array<float, C>, kHeadKernelSize> head_w{};
  float head_b = 0.0f;
  /// The trailing float of the stream, which overrides the JSON head_scale.
  float head_scale = 1.0f;
};

template <int C>
PlanarWeights<C> parse_weights(const std::vector<float>& weights)
{
  PlanarWeights<C> out;

  auto it = weights.begin();
  const auto end = weights.end();
  auto take = [&]() -> float {
    if (it == end)
      throw std::runtime_error("A2PlanarModel: weight stream exhausted");
    return *it++;
  };

  for (int i = 0; i < C; i++)
    out.rechannel_w[i] = take();

  for (int li = 0; li < kNumLayers; li++)
  {
    PlanarLayerWeights<C>& L = out.layers[li];
    L.kernel_size = kKernelSizes[li];
    L.dilation = kDilations[li];
    L.max_lookback = (L.kernel_size - 1) * L.dilation;
    const int K = L.kernel_size;

    // Conv1D read order: for i in out, for j in in, for k in taps.
    L.conv_w.assign(static_cast<size_t>(K) * C * C, 0.0f);
    for (int i = 0; i < C; i++)
      for (int j = 0; j < C; j++)
        for (int k = 0; k < K; k++)
          L.conv_w[static_cast<size_t>(k) * C * C + static_cast<size_t>(j) * C + i] = take();
    for (int i = 0; i < C; i++)
      L.conv_b[i] = take();

    for (int i = 0; i < C; i++)
      L.mixin_w[i] = take();

    // Conv1x1 read order: for i in out, for j in in.
    for (int i = 0; i < C; i++)
      for (int j = 0; j < C; j++)
        L.l1x1_w[static_cast<size_t>(j) * C + i] = take();
    for (int i = 0; i < C; i++)
      L.l1x1_b[i] = take();
  }

  for (int j = 0; j < C; j++)
    for (int k = 0; k < kHeadKernelSize; k++)
      out.head_w[k][j] = take();
  out.head_b = take();
  out.head_scale = take();

  if (it != end)
  {
    std::stringstream ss;
    ss << "A2PlanarModel: weight stream has " << std::distance(it, end) << " trailing values";
    throw std::runtime_error(ss.str());
  }

  return out;
}

/// Receptive field, counted exactly as A2FastModel counts it, so the planar
/// models warm up over the same number of samples as the code they replace.
int planar_prewarm_samples()
{
  int prewarm = 1;
  for (int li = 0; li < kNumLayers; li++)
    prewarm += (kKernelSizes[li] - 1) * kDilations[li];
  prewarm += kHeadKernelSize - 1;
  return prewarm;
}

// -----------------------------------------------------------------------------
// Planar history ring: C channel planes side by side, one linear buffer each,
// written forward and memmoved back when it runs out.
//
// Each plane holds two lookback windows plus one maximum block. A block
// can therefore read every delayed tap contiguously, including after rewind.
// -----------------------------------------------------------------------------
template <int C>
struct PlanarRing
{
  std::vector<float> data;
  int cap = 0; ///< columns per plane
  int stride = 0; ///< distance between channel planes (== cap here)
  int wpos = 0;
  int lookback = 0;

  void reset(int max_lookback, int max_buffer)
  {
    lookback = max_lookback;
    cap = 2 * max_lookback + max_buffer;
    stride = cap;
    data.assign(static_cast<size_t>(C) * stride, 0.0f);
    wpos = max_lookback;
  }

  float* plane(int c) { return data.data() + static_cast<size_t>(c) * stride; }
  const float* plane(int c) const { return data.data() + static_cast<size_t>(c) * stride; }

  /// Make room for an n-frame write, rewinding if it would not fit.
  void prepare(int n)
  {
    if (wpos + n > cap)
    {
      for (int c = 0; c < C; c++)
        std::memmove(plane(c), plane(c) + (wpos - lookback), static_cast<size_t>(lookback) * sizeof(float));
      wpos = lookback;
    }
  }

  /// Where an n-frame block is written. Always one contiguous run.
  float* write_ptr(int c) { return plane(c) + wpos; }

  void commit(int n) { wpos += n; }

  /// First column of an n-frame read looking `lookback_frames` further back than
  /// the block just written.
  int tap(int lookback_frames, int n) const { return wpos - n - lookback_frames; }
};

// -----------------------------------------------------------------------------
// Prewarm-state cache, planar equivalent of A2FastModel's. A ring holding
// steady-state silence has every column equal to the last one written, so
// caching that one column per channel plane is enough to rebuild the whole
// ring later without reprocessing silence.
// -----------------------------------------------------------------------------
template <int C, typename Cache>
void CacheRingState(const PlanarRing<C>& ring, Cache& cache)
{
  const int last_column = ring.wpos - 1;
  for (int c = 0; c < C; c++)
    cache[c] = ring.plane(c)[last_column];
}

template <int C, typename Cache>
void RestoreRingFromCache(PlanarRing<C>& ring, const Cache& cache)
{
  for (int c = 0; c < C; c++)
  {
    float* p = ring.plane(c);
    std::fill(p, p + ring.cap, cache[c]);
  }
  ring.wpos = ring.lookback;
}

// =============================================================================
// Channels == 3 (A2 nano)
//
// Reproduces a2_fast's `if constexpr (Channels == 3)` branch: the fully
// unrolled scalar 3x3 GEMV, bias-seeded at tap 0, inputs in increasing order,
// mixin contracted into an FMA, then LeakyReLU, head_sum, layer1x1 residual.
// Each NEON lane runs that chain for its own frame.
//
// Per conv tap this is 3 loads and 9 vfmaq_laneq_f32 per 4 frames, against
// a2_fast's 9 scalar FMAs per frame.
// =============================================================================

constexpr int kNanoTile = 32;
constexpr int kNanoVecs = kNanoTile / 4;

/// One layer's weights, padded to four lanes so each group of three is a single
/// vector load addressed by lane.
struct NanoLayer
{
  int kernel_size = 0;
  int dilation = 0;
  int max_lookback = 0;
  /// kernel_size x 12 floats: nine weights then three pad, per tap.
  std::vector<float> conv_w;
  std::array<float, 4> conv_b{};
  std::array<float, 4> mixin_w{};
  /// Twelve floats: nine layer1x1 weights then three pad.
  std::array<float, 12> l1x1_w{};
  std::array<float, 4> l1x1_b{};
};

class A2PlanarNano : public DSP
{
  static constexpr int C = 3;
  using Ring = PlanarRing<C>;

public:
  A2PlanarNano(const std::vector<float>& weights, double expected_sample_rate)
  : DSP(/*in_channels=*/1, /*out_channels=*/1, expected_sample_rate)
  , _w(parse_weights<C>(weights))
  , _prewarm_samples(planar_prewarm_samples())
  {
    for (int li = 0; li < kNumLayers; li++)
    {
      const PlanarLayerWeights<C>& L = _w.layers[li];
      NanoLayer& P = _p[li];
      P.kernel_size = L.kernel_size;
      P.dilation = L.dilation;
      P.max_lookback = L.max_lookback;

      P.conv_w.assign(static_cast<size_t>(L.kernel_size) * 12, 0.0f);
      for (int k = 0; k < L.kernel_size; k++)
        for (int e = 0; e < 9; e++)
          P.conv_w[static_cast<size_t>(k) * 12 + e] = L.conv_w[static_cast<size_t>(k) * 9 + e];

      for (int i = 0; i < C; i++)
      {
        P.conv_b[i] = L.conv_b[i];
        P.mixin_w[i] = L.mixin_w[i];
        P.l1x1_b[i] = L.l1x1_b[i];
      }
      for (int e = 0; e < 9; e++)
        P.l1x1_w[e] = L.l1x1_w[e];
    }

    _head_w4.assign(static_cast<size_t>(kHeadKernelSize) * 4, 0.0f);
    for (int k = 0; k < kHeadKernelSize; k++)
      for (int j = 0; j < C; j++)
        _head_w4[static_cast<size_t>(k) * 4 + j] = _w.head_w[k][j];
  }

  ~A2PlanarNano() override = default;

  RuntimeDSPInfo GetRuntimeDSPInfo() const noexcept override
  {
    RuntimeDSPInfo info;
    info.runtime_class = RuntimeDSPClass::A2Fast3;
    return info;
  }

  int PrewarmSamples() override { return _prewarm_samples; }

  void prewarm() override
  {
    if (_has_cached_prewarm_state)
    {
      PrewarmFromCache();
      return;
    }
    DSP::prewarm();
    CacheStateAsPrewarmed();
  }

  void process(NAM_SAMPLE** input, NAM_SAMPLE** output, const int num_frames) override
  {
    if (num_frames > GetMaxBufferSize())
      SetMaxBufferSize(num_frames);
    const int N = num_frames;

    const NAM_SAMPLE* in0 = input[0];
    NAM_SAMPLE* out0 = output[0];

    // Rechannel straight into layer 0's ring: there is no scratch buffer for a
    // later pass to copy in.
    float* cond = _cond.data();
    _rings[0].prepare(N);
    float* const r0 = _rings[0].write_ptr(0);
    float* const r1 = _rings[0].write_ptr(1);
    float* const r2 = _rings[0].write_ptr(2);
    const float rw0 = _w.rechannel_w[0], rw1 = _w.rechannel_w[1], rw2 = _w.rechannel_w[2];
    for (int f = 0; f < N; f++)
    {
      const float x = static_cast<float>(in0[f]);
      cond[f] = x;
      r0[f] = rw0 * x;
      r1[f] = rw1 * x;
      r2[f] = rw2 * x;
    }
    _rings[0].commit(N);

    // No memset of head_sum: layer 0 writes it rather than accumulating onto it.
    for (int li = 0; li < kNumLayers; li++)
      dispatch_layer(li, N);

    head_forward(N);

    const float* head_out = _head_out.data();
    for (int f = 0; f < N; f++)
      out0[f] = static_cast<NAM_SAMPLE>(head_out[f]);
  }

protected:
  void SetMaxBufferSize(const int maxBufferSize) override
  {
    DSP::SetMaxBufferSize(maxBufferSize);

    _stride = maxBufferSize;
    _layer_in.assign(static_cast<size_t>(C) * _stride, 0.0f);
    _head_sum.assign(static_cast<size_t>(C) * _stride, 0.0f);
    _cond.assign(static_cast<size_t>(maxBufferSize), 0.0f);
    _head_out.assign(static_cast<size_t>(maxBufferSize), 0.0f);

    for (int li = 0; li < kNumLayers; li++)
      _rings[li].reset(_p[li].max_lookback, maxBufferSize);
    _head_ring.reset(kHeadKernelSize - 1, maxBufferSize);
  }

private:
  float* lin(int c) { return _layer_in.data() + static_cast<size_t>(c) * _stride; }
  float* hsum(int c) { return _head_sum.data() + static_cast<size_t>(c) * _stride; }

  void dispatch_layer(int li, int N)
  {
    // The last layer's layer1x1 residual is read by nothing -- there is no layer
    // 24, and the head reads head_sum -- so it is not computed. The first
    // layer's head_sum accumulate has nothing to accumulate onto, so it stores
    // instead, which is what makes the per-block memset unnecessary.
    const bool store_head = (li == 0);
    const bool do_l1x1 = (li != kNumLayers - 1);

    if (_p[li].kernel_size == 6)
    {
      if (store_head)
        layer_forward<6, true, true>(li, N);
      else if (do_l1x1)
        layer_forward<6, false, true>(li, N);
      else
        layer_forward<6, false, false>(li, N);
    }
    else
    {
      if (store_head)
        layer_forward<15, true, true>(li, N);
      else if (do_l1x1)
        layer_forward<15, false, true>(li, N);
      else
        layer_forward<15, false, false>(li, N);
    }
  }

  template <int K, bool StoreHead, bool DoL1x1>
  void layer_forward(int li, int N)
  {
    Ring& R = _rings[li];
    const NanoLayer& P = _p[li];

    const float* h[C] = {R.plane(0), R.plane(1), R.plane(2)};
    int tapb[K];
    for (int k = 0; k < K; k++)
      tapb[k] = R.tap((K - 1 - k) * P.dilation, N);

    // Residual destination: the next layer's ring, so no layer ever copies its
    // input in from a scratch buffer.
    Ring* next = nullptr;
    float* d[C];
    if (li + 1 < kNumLayers)
    {
      next = &_rings[li + 1];
      next->prepare(N);
      for (int c = 0; c < C; c++)
        d[c] = next->write_ptr(c);
    }
    else
    {
      for (int c = 0; c < C; c++)
        d[c] = lin(c);
    }

    float* hs[C] = {hsum(0), hsum(1), hsum(2)};

    int f = 0;
    for (; f + kNanoTile <= N; f += kNanoTile)
      tile<K, kNanoVecs, StoreHead, DoL1x1>(P, h, tapb, f, d, hs);
    for (; f + 4 <= N; f += 4)
      tile<K, 1, StoreHead, DoL1x1>(P, h, tapb, f, d, hs);
    for (; f < N; f++)
      frame_scalar<K, StoreHead, DoL1x1>(P, h, tapb, f, d, hs);

    if (next != nullptr)
      next->commit(N);
  }

  /// NVEC x 4 frames, three channel accumulators per vector. z stays in
  /// registers across every tap instead of making a round trip to memory per
  /// tap per frame.
  template <int K, int NVEC, bool StoreHead, bool DoL1x1>
  inline void tile(const NanoLayer& P, const float* const* h, const int (&tapb)[K], int f0,
                                 float* const* d, float* const* hs)
  {
    const LaneWeights<1> cb(P.conv_b.data());
    float32x4_t a0[NVEC], a1[NVEC], a2[NVEC];
    for (int v = 0; v < NVEC; v++)
    {
      a0[v] = cb.dup<0>();
      a1[v] = cb.dup<1>();
      a2[v] = cb.dup<2>();
    }

    const float* cw = P.conv_w.data();
    for (int k = 0; k < K; k++)
    {
      // Nine weights then three pad, per tap: [out i][in j] at j * 3 + i.
      const LaneWeights<3> w(cw + static_cast<size_t>(k) * 12);
      const int b = tapb[k] + f0;
      for (int v = 0; v < NVEC; v++)
      {
        const float32x4_t s0 = vld1q_f32(h[0] + b + 4 * v);
        const float32x4_t s1 = vld1q_f32(h[1] + b + 4 * v);
        const float32x4_t s2 = vld1q_f32(h[2] + b + 4 * v);
        a0[v] = w.fma<0>(a0[v], s0);
        a1[v] = w.fma<1>(a1[v], s0);
        a2[v] = w.fma<2>(a2[v], s0);
        a0[v] = w.fma<3>(a0[v], s1);
        a1[v] = w.fma<4>(a1[v], s1);
        a2[v] = w.fma<5>(a2[v], s1);
        a0[v] = w.fma<6>(a0[v], s2);
        a1[v] = w.fma<7>(a1[v], s2);
        a2[v] = w.fma<8>(a2[v], s2);
      }
    }

    post<K, NVEC, StoreHead, DoL1x1>(P, h, tapb[K - 1], f0, a0, a1, a2, d, hs);
  }

  /// Everything after the conv: mixin, LeakyReLU, head_sum, layer1x1 residual.
  /// `last_tap` is the base of the offset-0 tap, i.e. this block's own input --
  /// reloading it here is cheaper than carrying it through the tap loop, which
  /// is what decides how wide the tile can usefully get.
  template <int K, int NVEC, bool StoreHead, bool DoL1x1>
  inline void post(const NanoLayer& P, const float* const* h, int last_tap, int f0,
                                 float32x4_t (&a0)[NVEC], float32x4_t (&a1)[NVEC], float32x4_t (&a2)[NVEC],
                                 float* const* d, float* const* hs)
  {
    const LaneWeights<1> M(P.mixin_w.data());
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t slope = vdupq_n_f32(kLeakySlope);
    const float* cond = _cond.data();

    for (int v = 0; v < NVEC; v++)
    {
      const float32x4_t cf = vld1q_f32(cond + f0 + 4 * v);
      // Contracted, unlike the C=8 mixin: a2_fast's 3-channel branch writes
      // `a += mixin * cond` as one FMA, so one rounding is the correct order.
      a0[v] = M.fma<0>(a0[v], cf);
      a1[v] = M.fma<1>(a1[v], cf);
      a2[v] = M.fma<2>(a2[v], cf);
      a0[v] = vbslq_f32(vcltq_f32(a0[v], zero), vmulq_f32(a0[v], slope), a0[v]);
      a1[v] = vbslq_f32(vcltq_f32(a1[v], zero), vmulq_f32(a1[v], slope), a1[v]);
      a2[v] = vbslq_f32(vcltq_f32(a2[v], zero), vmulq_f32(a2[v], slope), a2[v]);
    }

    for (int v = 0; v < NVEC; v++)
    {
      const int o = f0 + 4 * v;
      if constexpr (StoreHead)
      {
        // Kept as an add against +0.0 rather than a plain store: 0.0f + (-0.0f)
        // is +0.0f, so storing would differ from a2_fast on a signed zero. One
        // vector add per four frames in one layer, and the exactness is then a
        // fact rather than an argument about whether that case can arise.
        vst1q_f32(hs[0] + o, vaddq_f32(zero, a0[v]));
        vst1q_f32(hs[1] + o, vaddq_f32(zero, a1[v]));
        vst1q_f32(hs[2] + o, vaddq_f32(zero, a2[v]));
      }
      else
      {
        vst1q_f32(hs[0] + o, vaddq_f32(vld1q_f32(hs[0] + o), a0[v]));
        vst1q_f32(hs[1] + o, vaddq_f32(vld1q_f32(hs[1] + o), a1[v]));
        vst1q_f32(hs[2] + o, vaddq_f32(vld1q_f32(hs[2] + o), a2[v]));
      }
    }

    if constexpr (DoL1x1)
    {
      // Nine weights then three pad: [out i][in j] at j * 3 + i, as the conv.
      const LaneWeights<3> L(P.l1x1_w.data());
      const LaneWeights<1> LBias(P.l1x1_b.data());

      for (int v = 0; v < NVEC; v++)
      {
        const int o = f0 + 4 * v;
        float32x4_t o0 = LBias.dup<0>();
        float32x4_t o1 = LBias.dup<1>();
        float32x4_t o2 = LBias.dup<2>();
        o0 = L.fma<0>(o0, a0[v]);
        o0 = L.fma<3>(o0, a1[v]);
        o0 = L.fma<6>(o0, a2[v]);
        o1 = L.fma<1>(o1, a0[v]);
        o1 = L.fma<4>(o1, a1[v]);
        o1 = L.fma<7>(o1, a2[v]);
        o2 = L.fma<2>(o2, a0[v]);
        o2 = L.fma<5>(o2, a1[v]);
        o2 = L.fma<8>(o2, a2[v]);
        vst1q_f32(d[0] + o, vaddq_f32(vld1q_f32(h[0] + last_tap + o), o0));
        vst1q_f32(d[1] + o, vaddq_f32(vld1q_f32(h[1] + last_tap + o), o1));
        vst1q_f32(d[2] + o, vaddq_f32(vld1q_f32(h[2] + last_tap + o), o2));
      }
    }
  }

  /// The last few frames of a block that is not a multiple of four. Same
  /// operation order as the vector path, one frame at a time.
  template <int K, bool StoreHead, bool DoL1x1>
  void frame_scalar(const NanoLayer& P, const float* const* h, const int (&tapb)[K], int f, float* const* d,
                    float* const* hs)
  {
    float a[C] = {P.conv_b[0], P.conv_b[1], P.conv_b[2]};
    for (int k = 0; k < K; k++)
    {
      const float* wk = P.conv_w.data() + static_cast<size_t>(k) * 12;
      const float s0 = h[0][tapb[k] + f];
      const float s1 = h[1][tapb[k] + f];
      const float s2 = h[2][tapb[k] + f];
      // Spelled as fused rather than written `a += w * s` and left to
      // -ffp-contract. Both compile to the same instruction where contraction is
      // on, and this way the tail's exactness is a property of the source
      // instead of a property of a flag.
      a[0] = __builtin_fmaf(wk[0], s0, a[0]);
      a[1] = __builtin_fmaf(wk[1], s0, a[1]);
      a[2] = __builtin_fmaf(wk[2], s0, a[2]);
      a[0] = __builtin_fmaf(wk[3], s1, a[0]);
      a[1] = __builtin_fmaf(wk[4], s1, a[1]);
      a[2] = __builtin_fmaf(wk[5], s1, a[2]);
      a[0] = __builtin_fmaf(wk[6], s2, a[0]);
      a[1] = __builtin_fmaf(wk[7], s2, a[1]);
      a[2] = __builtin_fmaf(wk[8], s2, a[2]);
    }

    const float cf = _cond[f];
    for (int c = 0; c < C; c++)
    {
      a[c] = __builtin_fmaf(P.mixin_w[c], cf, a[c]);
      a[c] = (a[c] < 0.0f) ? a[c] * kLeakySlope : a[c];
      if constexpr (StoreHead)
        hs[c][f] = 0.0f + a[c];
      else
        hs[c][f] = hs[c][f] + a[c];
    }

    if constexpr (DoL1x1)
    {
      for (int c = 0; c < C; c++)
      {
        float o = P.l1x1_b[c];
        o = __builtin_fmaf(P.l1x1_w[0 + c], a[0], o);
        o = __builtin_fmaf(P.l1x1_w[3 + c], a[1], o);
        o = __builtin_fmaf(P.l1x1_w[6 + c], a[2], o);
        d[c][f] = h[c][tapb[K - 1] + f] + o;
      }
    }
  }

  /// Head rechannel: K=16, dilation 1, three channels down to one, plus bias and
  /// scale. In planar layout this is 48 vector FMAs per four frames where
  /// a2_fast does 48 scalar FMAs per frame.
  void head_forward(int N)
  {
    _head_ring.prepare(N);
    for (int c = 0; c < C; c++)
      std::memcpy(_head_ring.write_ptr(c), hsum(c), static_cast<size_t>(N) * sizeof(float));
    _head_ring.commit(N);

    int hb[kHeadKernelSize];
    for (int k = 0; k < kHeadKernelSize; k++)
      hb[k] = _head_ring.tap(kHeadKernelSize - 1 - k, N);

    const float* p[C] = {_head_ring.plane(0), _head_ring.plane(1), _head_ring.plane(2)};
    const float* hw = _head_w4.data();
    const float scale = _w.head_scale;
    float* out = _head_out.data();

    int f = 0;
    for (; f + 4 <= N; f += 4)
    {
      float32x4_t y = vdupq_n_f32(_w.head_b);
      for (int k = 0; k < kHeadKernelSize; k++)
      {
        const LaneWeights<1> W(hw + static_cast<size_t>(k) * 4);
        y = W.fma<0>(y, vld1q_f32(p[0] + hb[k] + f));
        y = W.fma<1>(y, vld1q_f32(p[1] + hb[k] + f));
        y = W.fma<2>(y, vld1q_f32(p[2] + hb[k] + f));
      }
      vst1q_f32(out + f, vmulq_n_f32(y, scale));
    }
    for (; f < N; f++)
    {
      float y = _w.head_b;
      for (int k = 0; k < kHeadKernelSize; k++)
      {
        const float* w = hw + static_cast<size_t>(k) * 4;
        y = __builtin_fmaf(w[0], p[0][hb[k] + f], y);
        y = __builtin_fmaf(w[1], p[1][hb[k] + f], y);
        y = __builtin_fmaf(w[2], p[2][hb[k] + f], y);
      }
      out[f] = y * scale;
    }
  }

  void PrewarmFromCache()
  {
    for (int li = 0; li < kNumLayers; li++)
      RestoreRingFromCache(_rings[li], _cached_layer_state[li]);
    RestoreRingFromCache(_head_ring, _cached_head_state);
  }

  void CacheStateAsPrewarmed()
  {
    for (int li = 0; li < kNumLayers; li++)
      CacheRingState(_rings[li], _cached_layer_state[li]);
    CacheRingState(_head_ring, _cached_head_state);
    _has_cached_prewarm_state = true;
  }

  PlanarWeights<C> _w;
  int _prewarm_samples = 0;

  std::array<NanoLayer, kNumLayers> _p;
  std::vector<float> _head_w4;

  std::array<Ring, kNumLayers> _rings;
  Ring _head_ring;

  std::array<std::array<float, C>, kNumLayers> _cached_layer_state{};
  std::array<float, C> _cached_head_state{};
  bool _has_cached_prewarm_state = false;

  std::vector<float> _layer_in;
  std::vector<float> _head_sum;
  std::vector<float> _cond;
  std::vector<float> _head_out;
  int _stride = 0;
};

} // namespace

std::unique_ptr<DSP> create_a2_planar_nano(const std::vector<float>& weights, double expected_sample_rate)
{
  return std::make_unique<A2PlanarNano>(weights, expected_sample_rate);
}

} // namespace a2_fast
} // namespace wavenet
} // namespace nam

  #endif // NAM_A2_PLANAR
#endif // NAM_ENABLE_A2_FAST

#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "dsp.h"
#include "model_config.h"
#include "slimmable.h"

namespace nam
{
namespace container
{

struct Submodel
{
  double max_value;
  std::unique_ptr<DSP> model;
};

/// \brief A container model that holds multiple submodels at different sizes
///
/// SetSlimmableSize selects the active submodel based on the max_value thresholds.
/// Each submodel covers values up to (but not including) its max_value.
/// The last submodel is the fallback for values at or above the last threshold.
class ContainerModel : public DSP, public SlimmableModel
{
public:
  /// \brief Constructor
  /// \param submodels Vector of submodels sorted by max_value ascending
  /// \param expected_sample_rate Expected sample rate in Hz
  ContainerModel(std::vector<Submodel> submodels, const double expected_sample_rate,
                 std::optional<size_t> selected_index = std::nullopt);

  void process(NAM_SAMPLE** input, NAM_SAMPLE** output, const int num_frames) override;
  void prewarm() override;
  void Reset(const double sampleRate, const int maxBufferSize) override;
  void SetSlimmableSize(const double val) override;
  RuntimeDSPInfo GetRuntimeDSPInfo() const noexcept override;
  double GetInputLevel() const override;
  double GetLoudness() const override;
  double GetOutputLevel() const override;
  bool HasInputLevel() const override;
  bool HasLoudness() const override;
  bool HasOutputLevel() const override;

protected:
  int PrewarmSamples() override { return 0; }

private:
  std::vector<Submodel> _submodels;
  std::atomic<size_t> _active_index{0};
  std::mutex _slim_set_mutex;

  const DSP& _active_model() const;
};

// Config / registration

struct ContainerConfig : public ModelConfig
{
  nlohmann::json raw_config;
  double sample_rate;
  // A host whose cache key includes size can retain just one child. Missing
  // children are not switchable; changing the selected child requires reload.
  std::optional<double> selected_size;

  std::unique_ptr<DSP> create(std::vector<float> weights, double sampleRate) override;
};

std::unique_ptr<ModelConfig> create_config(const nlohmann::json& config, double sampleRate);

} // namespace container
} // namespace nam

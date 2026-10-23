#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <sstream>

#include "container.h"
#include "get_dsp.h"
#include "model_config.h"

namespace nam
{
namespace container
{

// =============================================================================
// ContainerModel
// =============================================================================

ContainerModel::ContainerModel(std::vector<Submodel> submodels, const double expected_sample_rate,
                               const std::optional<size_t> selected_index)
: DSP(1, 1, expected_sample_rate)
, _submodels(std::move(submodels))
{
  if (_submodels.empty())
    throw std::runtime_error("ContainerModel: no submodels provided");

  // Validate ordering and that final max_value covers 1.0
  for (size_t i = 1; i < _submodels.size(); ++i)
  {
    if (_submodels[i].max_value <= _submodels[i - 1].max_value)
      throw std::runtime_error("ContainerModel: submodels must be sorted by ascending max_value");
  }
  if (_submodels.back().max_value < 1.0)
    throw std::runtime_error("ContainerModel: last submodel max_value must be >= 1.0");

  _active_index = selected_index.value_or(_submodels.size() - 1);
  if (_active_index >= _submodels.size() || !_submodels[_active_index].model)
    throw std::runtime_error("ContainerModel: selected submodel is missing");

  // Validate all submodels have the same expected sample rate
  for (const auto& sm : _submodels)
  {
    if (!sm.model)
    {
      if (!selected_index)
        throw std::runtime_error("ContainerModel: missing submodel without fixed selection");
      continue;
    }
    double sr = sm.model->GetExpectedSampleRate();
    if (sr != expected_sample_rate && sr != NAM_UNKNOWN_EXPECTED_SAMPLE_RATE
        && expected_sample_rate != NAM_UNKNOWN_EXPECTED_SAMPLE_RATE)
    {
      std::stringstream ss;
      ss << "ContainerModel: submodel sample rate mismatch (expected " << expected_sample_rate << ", got " << sr << ")";
      throw std::runtime_error(ss.str());
    }
  }

}

const DSP& ContainerModel::_active_model() const
{
  const size_t active_index = _active_index.load(std::memory_order_acquire);
  return *_submodels[active_index].model;
}

bool ContainerModel::HasInputLevel() const
{
  return DSP::HasInputLevel() || _active_model().HasInputLevel();
}

double ContainerModel::GetInputLevel() const
{
  return DSP::HasInputLevel() ? DSP::GetInputLevel() : _active_model().GetInputLevel();
}

bool ContainerModel::HasLoudness() const
{
  return DSP::HasLoudness() || _active_model().HasLoudness();
}

double ContainerModel::GetLoudness() const
{
  return DSP::HasLoudness() ? DSP::GetLoudness() : _active_model().GetLoudness();
}

bool ContainerModel::HasOutputLevel() const
{
  return DSP::HasOutputLevel() || _active_model().HasOutputLevel();
}

double ContainerModel::GetOutputLevel() const
{
  return DSP::HasOutputLevel() ? DSP::GetOutputLevel() : _active_model().GetOutputLevel();
}

void ContainerModel::process(NAM_SAMPLE** input, NAM_SAMPLE** output, const int num_frames)
{
  const size_t active_index = _active_index.load(std::memory_order_acquire);
  _submodels[active_index].model->process(input, output, num_frames);
}

void ContainerModel::prewarm()
{
  const size_t active_index = _active_index.load(std::memory_order_acquire);
  _submodels[active_index].model->prewarm();
}

RuntimeDSPInfo ContainerModel::GetRuntimeDSPInfo() const noexcept
{
  const size_t active_index = _active_index.load(std::memory_order_acquire);
  RuntimeDSPInfo info = _submodels[active_index].model->GetRuntimeDSPInfo();
  info.active_submodel_index = static_cast<int>(active_index);
  info.is_container = true;
  return info;
}

void ContainerModel::Reset(const double sampleRate, const int maxBufferSize)
{
  std::lock_guard<std::mutex> lock(_slim_set_mutex);

  // Keep the container's reset state in sync before resetting the active child.
  mExternalSampleRate = sampleRate;
  mHaveExternalSampleRate = true;
  SetMaxBufferSize(maxBufferSize);

  const size_t active_index = _active_index.load(std::memory_order_acquire);
  _submodels[active_index].model->Reset(sampleRate, maxBufferSize);
}

void ContainerModel::SetSlimmableSize(const double val)
{
  size_t active_index = _submodels.size() - 1;
  for (size_t i = 0; i < _submodels.size(); ++i)
  {
    if (val < _submodels[i].max_value)
    {
      active_index = i;
      break;
    }
  }

  // Fast path: no change to active model.
  if (active_index == _active_index.load(std::memory_order_acquire))
  {
    return;
  }
  if (!_submodels[active_index].model)
    throw std::runtime_error("ContainerModel: reload required to change selected-only child");

  // Plugin host can deliver param changes from both UI/controller and processor paths.
  // Serialize reset so only one thread can perform model activation at a time.
  std::lock_guard<std::mutex> lock(_slim_set_mutex);
  if (active_index == _active_index.load(std::memory_order_acquire))
  {
    return;
  }
  // Setting _active_index puts the model in the RT path, so reset before doing that.
  const double sr = mHaveExternalSampleRate ? mExternalSampleRate : mExpectedSampleRate;
  _submodels[active_index].model->Reset(sr, GetMaxBufferSize());

  // Finally set when we're ready:
  _active_index.store(active_index, std::memory_order_release);
}

// =============================================================================
// Config / factory
// =============================================================================

std::unique_ptr<DSP> ContainerConfig::create(std::vector<float> weights, double sampleRate)
{
  (void)weights; // Container has no top-level weights

  const auto& submodels_json = raw_config.at("submodels");
  if (!submodels_json.is_array() || submodels_json.empty())
    throw std::runtime_error("SlimmableContainer: 'submodels' must be a non-empty array");

  std::vector<Submodel> submodels;
  submodels.reserve(submodels_json.size());

  size_t selected_index = submodels_json.size() - 1;
  if (selected_size)
  {
    for (size_t i = 0; i < submodels_json.size(); ++i)
    {
      if (*selected_size < submodels_json[i].at("max_value").get<double>())
      {
        selected_index = i;
        break;
      }
    }
  }

  for (size_t i = 0; i < submodels_json.size(); ++i)
  {
    const auto& entry = submodels_json[i];
    double max_val = entry.at("max_value").get<double>();
    if (!std::isfinite(max_val))
      throw std::runtime_error("SlimmableContainer: max_value must be finite");
    const auto& model_json = entry.at("model");

    // Validate sample-rate compatibility even for children this host will not
    // instantiate. The JSON is released after loading; inactive graphs and
    // weights are never retained in a selected-only cached object.
    const double child_rate = get_sample_rate_from_nam_file(model_json);
    if (child_rate != sampleRate && child_rate != NAM_UNKNOWN_EXPECTED_SAMPLE_RATE
        && sampleRate != NAM_UNKNOWN_EXPECTED_SAMPLE_RATE)
      throw std::runtime_error("ContainerModel: submodel sample rate mismatch");

    // Each submodel is a full NAM model spec (has architecture, config, weights, etc.)
    // The container prewarms only its active child. Warming every nested model
    // here makes loading scale with every available size, even though the host
    // may never select most of them.
    std::unique_ptr<DSP> dsp;
    if (!selected_size || i == selected_index)
      dsp = get_dsp(model_json, PrewarmMode::SKIP);

    submodels.push_back({max_val, std::move(dsp)});
  }

  return std::make_unique<ContainerModel>(std::move(submodels), sampleRate,
                                         selected_size ? std::optional<size_t>(selected_index) : std::nullopt);
}

std::unique_ptr<ModelConfig> create_config(const nlohmann::json& config, double sampleRate)
{
  auto c = std::make_unique<ContainerConfig>();
  c->raw_config = config;
  c->sample_rate = sampleRate;
  return c;
}

// Auto-register
static ConfigParserHelper _register_SlimmableContainer("SlimmableContainer", create_config);

} // namespace container
} // namespace nam

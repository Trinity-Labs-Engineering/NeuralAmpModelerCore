#pragma once

#include <optional>

namespace nam
{

class DSP;

/// \brief Hidden gain trims needed to place a NAM model on a common digital
/// reference while preserving the analog levels recorded during capture.
struct LevelCalibration
{
  std::optional<double> model_input_level_dbu;
  std::optional<double> model_output_level_dbu;
  std::optional<double> input_trim_db;
  std::optional<double> output_trim_db;
};

/// \brief Calculate calibration around a model using one common dBu-at-0-dBFS
/// reference. Missing or non-finite model metadata remains unset.
///
/// Input trim  = reference - model input level.
/// Output trim = model output level - reference.
/// Using the same reference on both sides makes adjacent calibrated NAM models
/// compose to upstream output level - downstream input level.
LevelCalibration GetLevelCalibration(const DSP& model, double reference_level_dbu);

} // namespace nam

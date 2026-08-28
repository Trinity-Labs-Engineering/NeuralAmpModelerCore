#include <cmath>
#include <stdexcept>

#include "calibration.h"
#include "dsp.h"

nam::LevelCalibration nam::GetLevelCalibration(const DSP& model, const double reference_level_dbu)
{
  if (!std::isfinite(reference_level_dbu))
    throw std::invalid_argument("NAM calibration reference level must be finite");

  LevelCalibration result;
  if (model.HasInputLevel())
  {
    const double model_level = model.GetInputLevel();
    if (std::isfinite(model_level))
    {
      result.model_input_level_dbu = model_level;
      result.input_trim_db = reference_level_dbu - model_level;
    }
  }
  if (model.HasOutputLevel())
  {
    const double model_level = model.GetOutputLevel();
    if (std::isfinite(model_level))
    {
      result.model_output_level_dbu = model_level;
      result.output_trim_db = model_level - reference_level_dbu;
    }
  }
  return result;
}

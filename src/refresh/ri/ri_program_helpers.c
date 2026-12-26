#include "ri_program_helpers.h"

void ri_load_slang_compute(struct RIDevice *device, struct RIProgram *prog, const char *name,
                           const char *entryPoint,
                           const struct RIBindlessLayout *externalLayouts,
                           size_t externalLayoutCount) {
  struct RIShaderArtifact bin = ri_program_load_shader_artifact(name, entryPoint);
  const struct RIProgramModuleStage stages[1] = {
      ri_program_module_stage_from_artifact(RI_PROGRAM_STAGE_COMPUTE, &bin, entryPoint),
  };
  ri_program_initialize(prog, device, stages, 1, externalLayouts, externalLayoutCount, name);
  ri_shader_artifact_free(&bin);
}

void ri_load_slang_graphics(struct RIDevice *device, struct RIProgram *prog, const char *vertName,
                            const char *fragName, const char *vertEntryPoint,
                            const char *fragEntryPoint,
                            const struct RIBindlessLayout *externalLayouts,
                            size_t externalLayoutCount) {
  if (!vertEntryPoint)
    vertEntryPoint = "vsMain";
  if (!fragEntryPoint)
    fragEntryPoint = "psMain";
  struct RIShaderArtifact vsBin = ri_program_load_shader_artifact(vertName, vertEntryPoint);
  struct RIShaderArtifact fsBin = ri_program_load_shader_artifact(fragName, fragEntryPoint);
  const struct RIProgramModuleStage stages[2] = {
      ri_program_module_stage_from_artifact(RI_PROGRAM_STAGE_VERTEX, &vsBin, vertEntryPoint),
      ri_program_module_stage_from_artifact(RI_PROGRAM_STAGE_FRAGMENT, &fsBin, fragEntryPoint),
  };
  ri_program_initialize(prog, device, stages, 2, externalLayouts, externalLayoutCount, fragName);
  ri_shader_artifact_free(&vsBin);
  ri_shader_artifact_free(&fsBin);
}

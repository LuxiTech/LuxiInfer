# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Mobile targets supported by the Native N2/HMX implementation."""

from dataclasses import dataclass

from executorch.backends.qualcomm.serialization.qc_schema import (
    _soc_info_table,
    HtpArch,
    QcomChipset,
)
from executorch.examples.qualcomm.oss_scripts.moe.build_manifest import (
    NATIVE_SOC_BY_ARCH,
)


SUPPORTED_ARCHES = tuple(HtpArch(arch) for arch in NATIVE_SOC_BY_ARCH)
EXPORT_SOC_MODELS = tuple(NATIVE_SOC_BY_ARCH.values())
SOC_MODELS = tuple(
    chipset.name
    for chipset, info in _soc_info_table.items()
    if info.htp_info.htp_arch in SUPPORTED_ARCHES
)
DSP_ARCHES = tuple(arch.name.lower() for arch in SUPPORTED_ARCHES)
PREFILL_GDN_CORES = (
    "chunked_mixed_fp16",
    "chunk128_hmx",
)


@dataclass(frozen=True)
class TargetConfig:
    soc_model: str = QcomChipset.SM8975.name

    @property
    def supports_chunk128_hmx(self):
        return self.soc_model in ("SM8750", "SM8850")

    @property
    def default_prefill_gdn_core(self):
        return "chunk128_hmx" if self.supports_chunk128_hmx else "chunked_mixed_fp16"

    def check_prefill_gdn_core(self, core):
        if core not in PREFILL_GDN_CORES:
            raise ValueError(f"Unsupported prefill_gdn_core: {core!r}")
        if core == "chunk128_hmx" and not self.supports_chunk128_hmx:
            raise ValueError("Chunk128 HMX requires SM8750 (HTP v79) or SM8850 (HTP v81)")

    @property
    def dsp_arch(self):
        return _soc_info_table[
            QcomChipset[self.soc_model]
        ].htp_info.htp_arch.name.lower()

    @classmethod
    def resolve(cls, soc_model=QcomChipset.SM8975.name, dsp_arch=None):
        if not isinstance(soc_model, str) or soc_model not in SOC_MODELS:
            raise ValueError(f"Native MoE requires an HTP architecture in {DSP_ARCHES}")
        target = cls(soc_model)
        expected = target.dsp_arch
        if dsp_arch is not None and dsp_arch != expected:
            raise ValueError(f"{soc_model} requires {expected}, received {dsp_arch}")
        return target

    def to_dict(self):
        return dict(soc_model=self.soc_model, dsp_arch=self.dsp_arch)

    def validate(self):
        self.resolve(self.soc_model)

    def check_manifest(self, metadata):
        # Existing frozen artifacts predate target metadata and are SM8975/V85.
        actual = TargetConfig.resolve(**metadata.get("target", {}))
        actual.validate()
        if actual != self:
            raise ValueError(
                f"Artifact target {actual.to_dict()} differs from {self.to_dict()}"
            )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--soc-model", choices=EXPORT_SOC_MODELS, required=True)
    args = parser.parse_args()
    try:
        target = TargetConfig.resolve(args.soc_model)
        print(int(HtpArch[target.dsp_arch.upper()]))
    except ValueError as error:
        parser.error(str(error))

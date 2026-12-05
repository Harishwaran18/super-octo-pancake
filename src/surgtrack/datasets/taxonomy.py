"""Multi-center surgical instrument taxonomy harmonization.

Unifies label spaces across major public and multi-hospital surgical datasets:
- EndoVis 2017 Robotic Instrument Segmentation (MICCAI)
- EndoVis 2018 Robotic Scene Segmentation (MICCAI)
- CholecTrack20 (Multi-perspective laparoscopic cholecystectomy tracking)
- m2cai16-tool-locations (Spatial bounding boxes in cholecystectomy)
- AutoLaparo (Laparoscopic hysterectomy tool segmentation & motion)
"""

from __future__ import annotations

HARMONIZED_INSTRUMENT_CLASSES: tuple[str, ...] = (
    "bipolar_forceps",
    "prograsp_forceps",
    "large_needle_driver",
    "monopolar_curved_scissors",
    "ultrasound_suction_irrigator",
    "clip_applier",
    "grasper_retractor",
)

CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(HARMONIZED_INSTRUMENT_CLASSES)}

DATASET_CLASS_ALIASES: dict[str, dict[str, str]] = {
    "endovis2017": {
        "bipolar forceps": "bipolar_forceps",
        "bipolar_forceps": "bipolar_forceps",
        "prograsp forceps": "prograsp_forceps",
        "prograsp_forceps": "prograsp_forceps",
        "large needle driver": "large_needle_driver",
        "large_needle_driver": "large_needle_driver",
        "vessel sealer": "bipolar_forceps",
        "grasping retractor": "grasper_retractor",
        "monopolar curved scissors": "monopolar_curved_scissors",
        "ultrasound probe": "ultrasound_suction_irrigator",
    },
    "endovis2018": {
        "bipolar_forceps": "bipolar_forceps",
        "prograsp_forceps": "prograsp_forceps",
        "large_needle_driver": "large_needle_driver",
        "monopolar_curved_scissors": "monopolar_curved_scissors",
        "ultrasound_probe": "ultrasound_suction_irrigator",
        "suction": "ultrasound_suction_irrigator",
        "clip_applier": "clip_applier",
    },
    "cholectrack20": {
        "grasper": "grasper_retractor",
        "bipolar": "bipolar_forceps",
        "hook": "monopolar_curved_scissors",
        "scissors": "monopolar_curved_scissors",
        "clipper": "clip_applier",
        "irrigator": "ultrasound_suction_irrigator",
        "specimenbag": "grasper_retractor",
    },
    "m2cai16": {
        "grasper": "grasper_retractor",
        "bipolar": "bipolar_forceps",
        "hook": "monopolar_curved_scissors",
        "scissors": "monopolar_curved_scissors",
        "clipper": "clip_applier",
        "irrigator": "ultrasound_suction_irrigator",
        "specimenbag": "grasper_retractor",
    },
    "autolaparo": {
        "grasping forceps": "grasper_retractor",
        "ligasure": "bipolar_forceps",
        "dissecting and grasping forceps": "prograsp_forceps",
        "electric hook": "monopolar_curved_scissors",
        "needle holder": "large_needle_driver",
        "suction and irrigation": "ultrasound_suction_irrigator",
    },
}

ROBOTIC_PLATFORM_METADATA: dict[str, dict[str, str]] = {
    "endovis2017": {"platform": "da_vinci_xi", "modality": "robotic_porcine"},
    "endovis2018": {"platform": "da_vinci_xi", "modality": "robotic_porcine"},
    "cholectrack20": {"platform": "laparoscopic_2d", "modality": "clinical_cholecystectomy"},
    "m2cai16": {"platform": "laparoscopic_2d", "modality": "clinical_cholecystectomy"},
    "autolaparo": {"platform": "laparoscopic_2d", "modality": "clinical_hysterectomy"},
    "hugo_ras": {"platform": "medtronic_hugo", "modality": "robotic_clinical"},
    "versius": {"platform": "cmr_versius", "modality": "robotic_clinical"},
}


def map_label(dataset_name: str, raw_label: str) -> tuple[int, str]:
    """Map a dataset-specific tool label to ``(harmonized_id, harmonized_name)``."""
    ds_key = dataset_name.strip().lower().replace("-", "").replace("_", "")
    # Normalize common dataset keys
    alias_lookup = {
        "endovis17": "endovis2017",
        "endovis2017": "endovis2017",
        "endovis18": "endovis2018",
        "endovis2018": "endovis2018",
        "cholectrack": "cholectrack20",
        "cholectrack20": "cholectrack20",
        "m2cai16": "m2cai16",
        "m2cai16toollocations": "m2cai16",
        "autolaparo": "autolaparo",
    }.get(ds_key, ds_key)

    normalized_raw = raw_label.strip().lower().replace("-", " ")
    ds_map = DATASET_CLASS_ALIASES.get(alias_lookup, {})

    if normalized_raw in ds_map:
        canonical = ds_map[normalized_raw]
    elif normalized_raw.replace(" ", "_") in ds_map:
        canonical = ds_map[normalized_raw.replace(" ", "_")]
    elif normalized_raw.replace(" ", "_") in CLASS_TO_ID:
        canonical = normalized_raw.replace(" ", "_")
    else:
        canonical = "grasper_retractor"

    return CLASS_TO_ID[canonical], canonical

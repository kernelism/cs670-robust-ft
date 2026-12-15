"""FMoW zero-shot prompts, identical for CLIP-L/14 and SkyCLIP-L/14.

Source: Parthav Elangovan's CLIP pipeline, github.com/Asphar0057/cs670-robust-finetuning-fmow at commit 10b0c35,
clip_fmow/clip_fmow.py: `TEMPLATES` and `class_names()` (= wilds.datasets.fmow_dataset.categories with "_" -> " ").
FMOW_CATEGORIES is that WILDS list; its order is the label index `y` of our compact dataset (classes.json).
"""

FMOW_CATEGORIES = [
    "airport", "airport_hangar", "airport_terminal", "amusement_park", "aquaculture", "archaeological_site", "barn",
    "border_checkpoint", "burial_site", "car_dealership", "construction_site", "crop_field", "dam",
    "debris_or_rubble", "educational_institution", "electric_substation", "factory_or_powerplant", "fire_station",
    "flooded_road", "fountain", "gas_station", "golf_course", "ground_transportation_station", "helipad",
    "hospital", "impoverished_settlement", "interchange", "lake_or_pond", "lighthouse", "military_facility",
    "multi-unit_residential", "nuclear_powerplant", "office_building", "oil_or_gas_facility", "park",
    "parking_lot_or_garage", "place_of_worship", "police_station", "port", "prison", "race_track", "railway_bridge",
    "recreational_facility", "road_bridge", "runway", "shipyard", "shopping_mall", "single-unit_residential",
    "smokestack", "solar_farm", "space_facility", "stadium", "storage_tank", "surface_mine", "swimming_pool",
    "toll_booth", "tower", "tunnel_opening", "waste_disposal", "water_treatment_facility", "wind_farm", "zoo",
]

CLASSNAMES = [c.replace("_", " ") for c in FMOW_CATEGORIES]

TEMPLATES = [
    "a satellite photo of {}.",
    "a satellite image of {}.",
    "an aerial view of {}.",
    "a centered satellite photo of {}.",
    "a overhead satellite image showing {}.",
]

import json
from pathlib import Path

import yaml


def build_json_schema(source_yaml_path: str) -> dict:
    with Path(source_yaml_path).open() as f:
        src = yaml.safe_load(f)
    active_modules_consts = []
    extraction_spec_properties = {}

    for mod_name, mod_body in src["modules"].items():
        # 1. Populate active_modules oneOf choices

        active_modules_consts.append({"const": mod_name, "description": mod_body["description"]})

        # 2. Populate extraction_spec features per module
        feature_items = []
        for feat_name, feat_desc in mod_body["features"].items():
            feature_items.append({"const": feat_name, "description": feat_desc})

        extraction_spec_properties[mod_name] = {
            "type": "array",
            "uniqueItems": True,
            "items": {"type": "string", "oneOf": feature_items},
        }

    # 3. Assemble structural boilerplate
    schema = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "title": src["meta"]["title"],
        "description": src["meta"]["description"],
        "type": "object",
        "additionalProperties": {"$ref": "#/definitions/Profile"},
        "definitions": {
            "Profile": {
                "type": "object",
                "required": [
                    "description",
                    "target_genre",
                    "target_vibe",
                    "active_modules",
                    "extraction_spec",
                ],
                "additionalProperties": False,
                "properties": {
                    "description": {
                        "type": "string",
                        "description": "Human-readable summary of what this profile optimizes for.",
                    },
                    "target_genre": {
                        "type": "string",
                        "description": "Primary genre this profile targets.",
                        "examples": [
                            "techno",
                            "house",
                            "jazz",
                            "ambient",
                            "dnb",
                            "hip-hop",
                            "classical",
                            "metal",
                        ],
                    },
                    "target_vibe": {
                        "type": "string",
                        "description": "Specific sub-style or mood label within the genre.",
                    },
                    "active_modules": {
                        "type": "array",
                        "description": "Which feature extraction modules to run.",
                        "minItems": 1,
                        "uniqueItems": True,
                        "items": {"type": "string", "oneOf": active_modules_consts},
                    },
                    "extraction_spec": {
                        "type": "object",
                        "description": "Features to extract per active module.",
                        "additionalProperties": False,
                        "properties": extraction_spec_properties,
                    },
                },
            }
        },
    }
    return schema


if __name__ == "__main__":
    src_path = "features.yaml"
    out_path = "schema.json"

    generated_schema = build_json_schema(src_path)

    with Path(out_path).open("w") as f:
        json.dump(generated_schema, f, indent=2)
